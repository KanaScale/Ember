"""One bounded TP4 static startup with current first-plan/VMM/packet probe.

This diagnostic checks a preparation seam, not graph execution or latency.
Its claim is released after the server stops, including failed startup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_sglang_custom_ar_screen import (
    allocation, assert_port_free, stop_server, wait_gpus_empty, wait_ready,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if len(args.gpus) != 4 or len(set(args.gpus)) != 4 or args.output.exists():
        raise ValueError('four unique GPUs and a new result directory required')
    lease_id = args.reservation_id or args.claim_id
    lease_kind = 'reservation' if args.reservation_id else 'claim'
    lease = allocation(lease_id, args.gpus, lease_kind)
    result = {'status': 'starting', 'lease_id': lease_id,
              'lease_kind': lease_kind,
              'gpus': args.gpus, 'lease_end': lease['end'],
              'model_capture_expected': False, 'model_graph_ready': False,
              'sources': {}}
    server = None
    old_handlers = {}

    def interrupted(number, frame):
        raise KeyboardInterrupt(f'signal {number}')

    try:
        args.output.mkdir(parents=True, exist_ok=False)
        # Graph 63 was captured with the qualified CustomAllReduceV2 overlay.
        # The stock Foundry pins select torch symmetric memory instead and
        # remove the push communicator required by this graph's first plan.
        qualified_foundry = {
            'integration/sglang/pins.py': '7323a7450867cd12d866c5bbb6dda78202b15f3691a3fc1fc21d57323000cf62',
            'integration/sglang/hooks.py': 'bc85ee924d8879406995e38561dcdf47648c03e5c4c951eefaab9bc8d12a9ac3',
            'libcuda_hook.so': 'f3a570aad9df651dccada43b181cfd5167a0c35d16324f8e7a2964521ca92379',
            'ops.cpython-312-x86_64-linux-gnu.so': 'dc8cf51b53e1f09ee670c7cc5957ed58d3cd3eb7bebb9acc6706cbc3a3addcbc',
        }
        for relative, expected in qualified_foundry.items():
            if _sha(args.foundry / 'foundry' / relative) != expected:
                raise ValueError(f'graph-63 qualified Foundry overlay changed: {relative}')
        config = args.output / 'foundry.toml'
        config.write_text(
            'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{(args.output / "archive").resolve()}"\n')
        result['sources']['foundry_config'] = _sha(config)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            old_handlers[number] = signal.getsignal(number)
            signal.signal(number, interrupted)
        for label, path in (('runner', args.worktree / 'python/sglang/srt/model_executor/model_runner.py'),
                            ('decode', args.worktree / 'python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py'),
                            ('attention', args.worktree / 'python/sglang/srt/layers/attention/flashinfer_backend.py'),
                            ('attention_factory', args.worktree / 'python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py'),
                            ('probe', Path(__file__)),
                            ('packet_adapter', Path(__file__).resolve().parents[1] / 'ember/graph63_attention_packet.py'),
                            ('vmm_adapter', Path(__file__).resolve().parents[1] / 'ember/graph63_activation_layout.py'),
                            ('foundry_ops', args.foundry / 'foundry/ops.cpython-312-x86_64-linux-gnu.so')):
            result['sources'][label] = _sha(path)
        actual_commit = subprocess.check_output(
            ['git', '-C', str(args.worktree), 'rev-parse', 'HEAD'], text=True).strip()
        if actual_commit != 'b8eab207d843333be3a5a6739678dd59fe47e89a':
            raise ValueError('SGLang base commit changed')
        result['sglang_commit'] = actual_commit
        assert_port_free(args.port)
        env = os.environ.copy()
        env.update({
            'CUDA_VISIBLE_DEVICES': ','.join(args.gpus),
            'PYTHONPATH': ':'.join((str(args.worktree / 'python'),
                                   str(args.foundry),
                                   str(Path(__file__).resolve().parents[1]))),
            'EMBER_GRAPH63_STATIC_PREP_SMOKE': '1',
            'EMBER_GRAPH63_LIVE_OWNER_PROBE': '1',
            'EMBER_GRAPH63_PROBE_DIR': str(args.output),
            'EMBER_GRAPH63_SHARED_LAYOUT': str(args.layout),
            'EMBER_GRAPH63_ATTENTION_OFFSETS': str(args.offsets),
            'EMBER_GRAPH63_PACKET_LIBRARY': str(args.library),
            'PYTHONUNBUFFERED': '1',
            'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION': '0',
            'SGLANG_ENABLE_PCIE_IPC_ALLREDUCE': '0',
            'TORCHDYNAMO_DISABLE': '1',
            'SGLANG_JIT_DEEPGEMM_PRECOMPILE': '0',
            'EMBER_FOUNDRY_CUSTOM_AR_PROBE': '1',
            'NVSHMEM_DISABLE_NCCL': '1',
            'NCCL_IB_DISABLE': '1',
            'NVSHMEM_REMOTE_TRANSPORT': 'none',
            'PYTORCH_CUDA_ALLOC_CONF': 'pinned_use_cuda_host_register:True,pinned_num_register_threads:8',
        })
        for name in ('EMBER_FOUNDRY_TP4_PULL_OBSERVE',
                     'EMBER_FOUNDRY_TP4_PULL_RESTORE',
                     'EMBER_BATCH_DIAGNOSTIC'):
            env.pop(name, None)
        command = [sys.executable, '-m', 'sglang.launch_server',
                   '--model-path', str(args.model), '--tp-size', '4',
                   '--host', '127.0.0.1', '--port', str(args.port),
                   '--dtype', 'bfloat16', '--context-length', '256',
                   '--max-running-requests', '64', '--mem-fraction-static', '0.6',
                   '--disable-radix-cache', '--attention-backend', 'flashinfer',
                   '--cuda-graph-backend-decode', 'full',
                   '--cuda-graph-backend-prefill', 'disabled',
                   '--disable-cuda-graph-padding', '--cuda-graph-max-bs-decode', '64',
                   '--cuda-graph-bs-decode', *map(str, range(1, 65)),
                   '--enforce-disable-flashinfer-allreduce-fusion',
                   '--cuda-graph-persistence', 'save',
                   '--cuda-graph-persistence-config', str(config)]
        result['command'] = command
        result['python'] = sys.executable
        started = time.monotonic()
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(command, cwd=args.worktree, env=env,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            result['server_pid'] = server.pid
            wait_ready(f'http://127.0.0.1:{args.port}', server,
                       started + args.startup_timeout, ready_path='/health')
        result['startup_seconds'] = time.monotonic() - started
        probes = [json.loads((args.output / f'rank-{rank}.json').read_text())
                  for rank in range(4)]
        result['ranks'] = [{key: value for key, value in probe.items()
                            if key != 'packet_sha256'} for probe in probes]
        if any(probe.get('status') != 'prepared-current-parameters' or
               probe.get('packets') != 64 for probe in probes):
            raise ValueError('incomplete four-rank current attention preparation')
        result['status'] = 'prepared-current-parameters'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if server is not None:
            stop_server(server)
            result['server_exit_code'] = server.returncode
        wait_gpus_empty(args.gpus)
        release = json.loads(subprocess.check_output(
            ['scheduler', 'reserve', 'cancel', lease_id] if lease_kind == 'reservation'
            else ['scheduler', 'claim', 'release', lease_id], text=True))
        result['release'] = release
        if args.output.exists():
            (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument('--claim-id')
    leases.add_argument('--reservation-id')
    parser.add_argument('--gpus', nargs=4, required=True)
    parser.add_argument('--worktree', type=Path, required=True)
    parser.add_argument('--foundry', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--offsets', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=31884)
    parser.add_argument('--startup-timeout', type=int, default=480)
    args = parser.parse_args()
    run(args)
