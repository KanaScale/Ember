"""Build and replay one current graph-63 image on a bounded TP4 startup.

Compare fixed-input logits with an eager forward in the same rank. This is a
diagnostic correctness check, not a serving or latency benchmark. The GPU
claim is released after the server stops, including failed startup.
"""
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
              'section_live_checks_skipped': args.skip_section_live_checks,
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
            'libcuda_hook.so': '5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00',
            'ops.cpython-312-x86_64-linux-gnu.so': 'ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148',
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
                            ('probe', args.isolated / 'experiments/graph63_live_owner_probe.py'),
                            ('operator_lowering', args.isolated / 'experiments/graph63_current_operator_lowering.py'),
                            ('attention_lowering', args.isolated / 'experiments/graph63_current_attention_lowering.py'),
                            ('norm_lowering', args.isolated / 'experiments/graph63_current_norm_lowering.py'),
                            ('tail_functions', args.isolated / 'experiments/graph63_current_tail_functions.py'),
                            ('tail_lowering', args.isolated / 'experiments/graph63_current_tail_lowering.py'),
                            ('full_graph', args.isolated / 'experiments/graph63_current_full_graph.py'),
                            ('serving_bridge', args.isolated / 'experiments/graph63_current_serving_bridge.py'),
                            ('sharedpath_bridge', args.isolated / 'experiments/graph63_sharedpath_bridge.py'),
                            ('distributed_push', args.isolated / 'ember/research/graph63_distributed_push.py'),
                            ('push_resources', args.isolated / 'ember/research/graph63_push_resources.py'),
                            ('tensor_resources', args.isolated / 'ember/bindings/current_tensor_resources.py'),
                            ('v2_sections', args.isolated / 'ember/research/current_v2_sections.py'),
                            ('operator_recipe', args.recipe),
                            ('missing_recipe', args.missing_recipe),
                            ('norm_source', args.norm_source),
                            ('tail_source', args.tail_source),
                            ('representative_graph', args.isolated / 'graph63-format-fixture.cugraph'),
                            ('operator_adapter', args.adapter_dir / 'ember_gemm_resource_view.so'),
                            ('packet_adapter', args.isolated / 'ember/research/graph63_attention_packet.py'),
                            ('vmm_adapter', args.repo / 'ember/research/graph63_activation_layout.py'),
                            ('foundry_ops', args.foundry / 'foundry/ops.cpython-312-x86_64-linux-gnu.so')):
            result['sources'][label] = _sha(path)
        if (result['sources']['runner'] !=
                ('836082098e445807f3232e9dbfcaecdfc0be278395ab01d89f4c22366539fbb1')
                or result['sources']['decode'] !=
                '627829047fb62295235ca643d95bd11d72b39544e8740b566eab7368aee4b683'):
            raise ValueError('graph-63 fixed SGLang source overlay changed')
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
                                   str(args.foundry), str(args.isolated),
                                   str(args.repo))),
            'EMBER_GRAPH63_STATIC_PREP_SMOKE': '1',
            'EMBER_GRAPH63_LIVE_OWNER_PROBE': '1',
            'EMBER_GRAPH63_SERVING_BRIDGE': '1' if args.serve_benchmark else '0',
            'EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS': '1' if args.skip_section_live_checks else '0',
            'EMBER_GRAPH63_SHARED_PATH': '1' if args.shared_path else '0',
            'EMBER_GRAPH63_SHARED_PATH_CAPTURE': '0',
            'EMBER_GRAPH63_SHARED_PROFILE_DIR': str(args.output),
            'EMBER_GRAPH63_PROBE_DIR': str(args.output),
            'EMBER_GRAPH63_SHARED_LAYOUT': str(args.layout),
            'EMBER_GRAPH63_ATTENTION_OFFSETS': str(args.offsets),
            'EMBER_GRAPH63_PACKET_LIBRARY': str(args.library),
            'EMBER_GRAPH63_OPERATOR_RECIPE': str(args.recipe),
            'EMBER_GRAPH63_MISSING_RECIPE': str(args.missing_recipe),
            'EMBER_GRAPH63_NORM_SOURCE': str(args.norm_source),
            'EMBER_GRAPH63_TAIL_SOURCE': str(args.tail_source),
            'EMBER_GRAPH63_REPRESENTATIVE_GRAPH': str(args.isolated / 'graph63-format-fixture.cugraph'),
            'EMBER_GRAPH63_ADAPTER_DIR': str(args.adapter_dir),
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
        result['server_launch_monotonic_ns'] = time.monotonic_ns()
        started = time.monotonic()
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(command, cwd=args.worktree, env=env,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            result['server_pid'] = server.pid
            wait_ready(f'http://127.0.0.1:{args.port}', server,
                       started + args.startup_timeout, ready_path='/health')
        result['server_ready_monotonic_ns'] = time.monotonic_ns()
        result['startup_seconds'] = time.monotonic() - started
        probes = [json.loads((args.output / f'rank-{rank}.json').read_text())
                  for rank in range(4)]
        result['ranks'] = [{key: value for key, value in probe.items()
                            if key != 'packet_sha256'} for probe in probes]
        if any(probe.get('status') != 'validated-current-full-graph-output' or
               probe.get('section_live_checks_skipped') is not args.skip_section_live_checks or
               probe.get('packets') != 64 or
               probe.get('operator_lowering', {}).get('nodes') != 705 or
               probe.get('function_registration', {}).get('native_handles') != 965 or
               probe.get('capture_calls_after_operators') != 0
               or probe.get('norm_lowering', {}).get('nodes') != 129
               or probe.get('capture_calls_after_norms') != 0
               or probe.get('attention_lowering', {}).get('nodes') != 128
               or set(probe.get('tail_functions', {})) != {'embedding', 'push', 'all_gather', 'softcap'}
               or probe.get('tail_lowering', {}).get('nodes') != 3
               or probe.get('capture_calls_after_tail') != 0
               or probe.get('full_graph_sections', {}).get('nodes') != 1095
               or probe.get('full_graph_sections', {}).get('kernels') != 1094
               or probe.get('native_graph_built') is not True
               or probe.get('output_sentinel') != {
                   'all_nan_before_replay': True,
                   'all_finite_after_replay': True,
               }
               or probe.get('output_comparison', {}).get('allclose_atol_0_05_rtol_0_005') is not True
               or probe.get('capture_calls_after_native_build') != 0
               or probe.get('capture_calls_after_attention') != 0
               for probe in probes):
            raise ValueError('incomplete four-rank current operator/attention lowering')
        result['model_graph_ready'] = True
        if args.serve_benchmark:
            if any(probe.get('serving_bridge') != {
                    'published': True, 'capture_bs': [1],
                    'full_decode_capture_calls': 0} for probe in probes):
                raise ValueError('four-rank batch-1 serving bridge not published')
            benchmark = args.repo / 'experiments/sglang_samehost_throughput.py'
            result['sources']['samehost_benchmark'] = _sha(benchmark)
            subprocess.run([
                sys.executable, str(benchmark),
                '--url', f'http://127.0.0.1:{args.port}',
                '--expected-hostname', socket.gethostname(),
                '--output', str(args.output / 'samehost'),
                '--concurrency', '1', '--runs', str(args.benchmark_runs),
                '--max-new-tokens', '32',
            ], cwd=args.repo, env=env, check=True)
            result['serving_benchmark'] = json.loads(
                (args.output / 'samehost/summary.json').read_text())
        result['status'] = 'validated-current-full-graph-output'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if server is not None:
            stop_server(server)
            result['server_exit_code'] = server.returncode
        wait_gpus_empty(args.gpus)
        if args.hold_reservation:
            result['release'] = 'held by outer multi-run window; release in its EXIT trap'
        else:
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
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--foundry', type=Path, required=True)
    parser.add_argument('--isolated', type=Path, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--missing-recipe', type=Path, required=True)
    parser.add_argument('--norm-source', type=Path, required=True)
    parser.add_argument('--tail-source', type=Path, required=True)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--offsets', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=31884)
    parser.add_argument('--startup-timeout', type=int, default=480)
    parser.add_argument('--serve-benchmark', action='store_true')
    parser.add_argument('--skip-section-live-checks', action='store_true',
                        help='disposable worker only: skip Python full-section liveness scans')
    parser.add_argument('--shared-path', action='store_true')
    parser.add_argument('--benchmark-runs', type=int, default=3)
    parser.add_argument('--hold-reservation', action='store_true',
                        help='only with a parent script that releases the lease in EXIT trap')
    args = parser.parse_args()
    run(args)
