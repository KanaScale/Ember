"""Same-host batch-1 full-capture reference for the current graph-63 bridge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from run_sglang_custom_ar_screen import (
    allocation, assert_port_free, stop_server, wait_gpus_empty, wait_ready,
)


EXPECTED = {
    'python/sglang/srt/model_executor/model_runner.py':
        'bcfa5d068eca382c512b5509c5d80aa812029e4814f4675005f4abfe07f1c449',
    'python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py':
        '627829047fb62295235ca643d95bd11d72b39544e8740b566eab7368aee4b683',
}
OVERLAY = {
    'integration/sglang/pins.py':
        '7323a7450867cd12d866c5bbb6dda78202b15f3691a3fc1fc21d57323000cf62',
    'integration/sglang/hooks.py':
        'bc85ee924d8879406995e38561dcdf47648c03e5c4c951eefaab9bc8d12a9ac3',
    'libcuda_hook.so':
        '5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00',
    'ops.cpython-312-x86_64-linux-gnu.so':
        'f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f',
}
BENCHMARK = '7450e7e7897238787a3713b89798bf81be5e9796caa9d4f6a937b1685d7431a4'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if args.output.exists() or len(set(args.gpus)) != 4:
        raise ValueError('new output and four unique GPUs required')
    lease_id = args.reservation_id or args.claim_id
    lease_kind = 'reservation' if args.reservation_id else 'claim'
    lease = allocation(lease_id, args.gpus, lease_kind)
    result = {'status': 'starting', 'lease_id': lease_id,
              'lease_kind': lease_kind,
              'gpus': args.gpus, 'lease_end': lease['end'], 'sources': {}}
    server = None
    old_handlers = {}
    try:
        actual_commit = subprocess.check_output(
            ['git', '-C', str(args.worktree), 'rev-parse', 'HEAD'],
            text=True).strip()
        if actual_commit != 'b8eab207d843333be3a5a6739678dd59fe47e89a':
            raise ValueError('SGLang reference commit changed')
        result['sglang_commit'] = actual_commit
        for relative, expected in EXPECTED.items():
            path = args.worktree / relative
            result['sources'][relative] = sha(path)
            if result['sources'][relative] != expected:
                raise ValueError(f'SGLang reference source changed: {relative}')
        for relative, expected in OVERLAY.items():
            path = args.foundry / 'foundry' / relative
            result['sources'][relative] = sha(path)
            if result['sources'][relative] != expected:
                raise ValueError(f'Foundry reference overlay changed: {relative}')
        benchmark = args.repo / 'experiments/sglang_samehost_throughput.py'
        if sha(benchmark) != BENCHMARK:
            raise ValueError('same-host benchmark changed')
        result['sources']['benchmark'] = BENCHMARK
        args.output.mkdir(parents=True, exist_ok=False)
        config = args.output / 'foundry.toml'
        config.write_text(
            'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{(args.output / "archive").resolve()}"\n')
        result['sources']['foundry_config'] = sha(config)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            old_handlers[number] = signal.getsignal(number)
            signal.signal(number, lambda n, f: (_ for _ in ()).throw(
                KeyboardInterrupt(f'signal {n}')))
        assert_port_free(args.port)
        env = os.environ.copy()
        env.update({
            'CUDA_VISIBLE_DEVICES': ','.join(args.gpus),
            'PYTHONPATH': ':'.join((str(args.worktree / 'python'),
                                   str(args.foundry), str(args.repo),
                                   str(args.isolated))),
            'PYTHONUNBUFFERED': '1',
            'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION': '0',
            'SGLANG_ENABLE_PCIE_IPC_ALLREDUCE': '0',
            'TORCHDYNAMO_DISABLE': '1',
            'SGLANG_JIT_DEEPGEMM_PRECOMPILE': '0',
            'EMBER_FOUNDRY_CUSTOM_AR_PROBE': '0',
            'NVSHMEM_DISABLE_NCCL': '1',
            'NCCL_IB_DISABLE': '1',
            'NVSHMEM_REMOTE_TRANSPORT': 'none',
            'PYTORCH_CUDA_ALLOC_CONF':
                'pinned_use_cuda_host_register:True,pinned_num_register_threads:8',
        })
        for name in ('EMBER_GRAPH63_STATIC_PREP_SMOKE',
                     'EMBER_GRAPH63_LIVE_OWNER_PROBE',
                     'EMBER_GRAPH63_SERVING_BRIDGE',
                     'EMBER_FOUNDRY_TP4_PULL_OBSERVE',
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
                   '--disable-cuda-graph-padding',
                   '--cuda-graph-max-bs-decode', '1',
                   '--cuda-graph-bs-decode', '1',
                   '--enforce-disable-flashinfer-allreduce-fusion',
                   '--cuda-graph-persistence', 'save',
                   '--cuda-graph-persistence-config', str(config)]
        result['command'] = command
        started = time.monotonic()
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(
                command, cwd=args.worktree, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            result['server_pid'] = server.pid
            wait_ready(f'http://127.0.0.1:{args.port}', server,
                       started + args.startup_timeout, ready_path='/health')
        result['startup_seconds'] = time.monotonic() - started
        bench_command = [
            sys.executable, str(benchmark),
            '--url', f'http://127.0.0.1:{args.port}',
            '--expected-hostname', socket.gethostname(),
            '--output', str(args.output / 'samehost'),
            '--concurrency', '1', '--runs', '3',
            '--max-new-tokens', '32',
            '--reference', str(args.reference),
        ]
        subprocess.run(bench_command, cwd=args.repo, env=env, check=True)
        result['serving_benchmark'] = json.loads(
            (args.output / 'samehost/summary.json').read_text())
        if not result['serving_benchmark']['all_outputs_match_reference']:
            raise ValueError('full-capture baseline differs from current graph output')
        result['status'] = 'validated-full-capture-reference'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if server is not None:
            stop_server(server)
            result['server_exit_code'] = server.returncode
        wait_gpus_empty(args.gpus)
        if args.hold_lease:
            result['release'] = 'held by controlling experiment until all stages finish'
        else:
            result['release'] = json.loads(subprocess.check_output(
                (['scheduler', 'reserve', 'cancel', lease_id] if lease_kind == 'reservation'
                 else ['scheduler', 'claim', 'release', lease_id]), text=True))
        if args.output.exists():
            (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument('--reservation-id')
    leases.add_argument('--claim-id')
    parser.add_argument('--gpus', nargs=4, required=True)
    parser.add_argument('--worktree', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--foundry', type=Path, required=True)
    parser.add_argument('--isolated', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=31884)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--hold-lease', action='store_true')
    run(parser.parse_args())
