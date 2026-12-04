"""Same binary, 64 graphs, common batch-1 entry: capture versus current binding."""
from __future__ import annotations

import argparse
from datetime import datetime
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
        'd8d9a04b7d809e9395727ce4d330afe4af8041da21d53bf4040babcb723b0fd2',
    'python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py':
        '627829047fb62295235ca643d95bd11d72b39544e8740b566eab7368aee4b683',
}
OVERLAY = {
    'integration/sglang/pins.py':
        '7323a7450867cd12d866c5bbb6dda78202b15f3691a3fc1fc21d57323000cf62',
    'integration/sglang/hooks.py':
        'b995facfbef12e82e097b9c1e1d6116555b111b601005f2dcbe73f2e4e959a83',
    'libcuda_hook.so':
        '5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00',
    'ops.cpython-312-x86_64-linux-gnu.so':
        '804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8',
}
BENCHMARK = '7450e7e7897238787a3713b89798bf81be5e9796caa9d4f6a937b1685d7431a4'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if args.output.exists() or len(set(args.gpus)) != 4:
        raise ValueError('new output and four unique GPUs required')
    if not 0 < args.ready_poll_seconds <= 1:
        raise ValueError('health polling interval must be in (0, 1] seconds')
    lease_id = args.reservation_id or args.claim_id
    lease_kind = 'reservation' if args.reservation_id else 'claim'
    lease = allocation(lease_id, args.gpus, lease_kind)
    end = datetime.fromisoformat(lease['end'])
    if (end-datetime.now(end.tzinfo)).total_seconds() < args.startup_timeout+300:
        raise TimeoutError('insufficient lease for startup, benchmark and cleanup')
    result = {'mode': args.mode, 'status': 'starting', 'lease_id': lease_id,
              'lease_kind': lease_kind,
              'gpus': args.gpus, 'lease_end': lease['end'], 'sources': {}}
    result['health_poll_seconds'] = args.ready_poll_seconds
    server = None
    stager = None
    old_handlers = {}
    try:
        actual_commit = subprocess.check_output(
            ['git', '-C', str(args.worktree), 'rev-parse', 'HEAD'],
            text=True).strip()
        if actual_commit != 'b8eab207d843333be3a5a6739678dd59fe47e89a':
            raise ValueError('SGLang reference commit changed')
        result['sglang_commit'] = actual_commit
        expected_sources = dict(EXPECTED)
        if args.operand_loader_manifest:
            loader = json.loads(args.operand_loader_manifest.read_bytes())
            if (loader.get('kind') != 'ember-current-operand-loader-v1' or
                    loader.get('base_sha256') != 'f5dd973d6d0d0d4d89f28cd933b72ee64f2df4c6adf7819a86a29fac8e008324'):
                raise ValueError('operand loader must derive from the qualified baseline')
            expected_sources['python/sglang/srt/model_loader/loader.py'] = loader['loader_sha256']
        if args.framework_source_manifest:
            manifest_bytes = args.framework_source_manifest.read_bytes()
            framework = json.loads(manifest_bytes)
            if (framework.get('kind') != 'ember-early-source-framework-v1'
                    or framework.get('base_sha256') != EXPECTED['python/sglang/srt/model_executor/model_runner.py']):
                raise ValueError('early Framework source must derive from the qualified baseline')
            expected_sources['python/sglang/srt/model_executor/model_runner.py'] = framework['model_runner_sha256']
            result['sources']['framework_source_manifest'] = hashlib.sha256(manifest_bytes).hexdigest()
        for relative, expected in expected_sources.items():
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
        result['sources']['sharedpath_bridge'] = sha(
            args.isolated / 'experiments/graph63_sharedpath_bridge.py')
        result['sources']['experiment_runner'] = sha(__file__)
        import inspect
        result['sources']['readiness_helper'] = sha(inspect.getsourcefile(wait_ready))
        for path in (args.layout, args.adapter_dir / 'ember_gemm_resource_view.so'):
            result['sources'][str(path)] = sha(path)
        args.output.mkdir(parents=True, exist_ok=False)
        config = (args.output / 'foundry.toml' if args.staged_package
                  else args.existing_config if args.mode == 'load'
                  else args.output / 'foundry.toml')
        if args.mode == 'load':
            import tomllib
            if not args.existing_config or not args.existing_config.is_file():
                raise ValueError('LOAD requires an existing SAVE config')
            original_config = args.existing_config.read_text()
            original_archive = Path(tomllib.loads(original_config)['workspace_root'])
            archive = args.output / 'archive' if args.staged_package else original_archive
            if not original_archive.is_dir():
                raise ValueError('SAVE archive missing')
            if args.staged_package:
                if not args.package_sha256 or not args.staged_package.is_file():
                    raise ValueError('staged LOAD requires a pinned compressed package')
                config.write_text(original_config.replace(
                    str(original_archive), str(archive)))
            result['archive_path'] = str(archive)
            result['archive_file_count'] = (None if args.staged_package else
                                            sum(p.is_file() for p in archive.rglob('*')))
        else:
            config.write_text(
                'base_addr = 0x600000000000\nregion_size = "256GB"\n'
                f'workspace_root = "{(args.output / "archive").resolve()}"\n')
        result['sources']['foundry_config'] = sha(config)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            old_handlers[number] = signal.getsignal(number)
            signal.signal(number, lambda n, f: (_ for _ in ()).throw(
                KeyboardInterrupt(f'signal {n}')))
        assert_port_free(args.port)
        env = {k: v for k, v in os.environ.items() if not k.startswith('EMBER_')}
        env.update({
            'CUDA_VISIBLE_DEVICES': ','.join(args.gpus),
            'PYTHONPATH': ':'.join((str(args.worktree / 'python'),
                                   str(args.foundry), str(args.isolated),
                                   str(args.repo))),
            'PYTHONUNBUFFERED': '1',
            'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION': '0',
            'SGLANG_ENABLE_PCIE_IPC_ALLREDUCE': '0',
            'TORCHDYNAMO_DISABLE': '1',
            'SGLANG_JIT_DEEPGEMM_PRECOMPILE': '0',
            'EMBER_FOUNDRY_CUSTOM_AR_PROBE': '1',
            'EMBER_FOUNDRY_TP4_PULL_OBSERVE': '1',
            'EMBER_GRAPH63_SHARED_PATH_CAPTURE': '1',
            'EMBER_GRAPH63_SHARED_PROFILE_DIR': str(args.output),
            'NVSHMEM_DISABLE_NCCL': '1',
            'NCCL_IB_DISABLE': '1',
            'NVSHMEM_REMOTE_TRANSPORT': 'none',
            'PYTORCH_CUDA_ALLOC_CONF':
                'pinned_use_cuda_host_register:True,pinned_num_register_threads:8',
        })
        for name in ('EMBER_GRAPH63_STATIC_PREP_SMOKE',
                     'EMBER_GRAPH63_LIVE_OWNER_PROBE',
                     'EMBER_GRAPH63_SERVING_BRIDGE',
                     'EMBER_FOUNDRY_TP4_PULL_RESTORE',
                     'EMBER_BATCH_DIAGNOSTIC'):
            env.pop(name, None)
        if args.mode == 'load':
            env.pop('EMBER_FOUNDRY_TP4_PULL_OBSERVE', None)
            env['EMBER_FOUNDRY_TP4_PULL_RESTORE'] = '1'
            if args.staged_package:
                env['EMBER_COMPACT_LOAD_READY'] = str(args.output / 'archive.ready')
                env['EMBER_COMPACT_LOAD_SHA256'] = args.package_sha256
        if args.mode == 'current':
            env.pop('EMBER_GRAPH63_SHARED_PATH_CAPTURE', None)
            assets = args.isolated / 'assets'
            env.update({
                'EMBER_GRAPH63_STATIC_PREP_SMOKE': '1',
                'EMBER_GRAPH63_LIVE_OWNER_PROBE': '1',
                'EMBER_GRAPH62_OPERATOR_ONLY': '1',
                'EMBER_MULTI_CURRENT_GRAPHS': '1',
                'EMBER_GRAPH_INDEX': '0',
                'EMBER_GRAPH25_FULL_GRAPH': '1',
                'EMBER_GRAPH25_CURRENT_PULL': '1',
                'EMBER_GRAPH62_SHAPE2_PLAN': '1',
                'EMBER_CURRENT_PREP_BATCH': '1',
                'EMBER_CURRENT_PREP_ALL_GRAPHS': '1',
                'EMBER_CURRENT_DEFER_OUTPUT_VALIDATION': '1',
                'EMBER_CURRENT_SHARED_PERFORMANCE': '1',
                'EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS': '1',
                'EMBER_CURRENT_GRAPH_INDICES': ','.join(map(str, range(64))),
                'EMBER_GRAPH63_PROBE_DIR': str(args.output),
                'EMBER_GRAPH63_SHARED_LAYOUT': str(args.layout),
                'EMBER_GRAPH63_ADAPTER_DIR': str(args.adapter_dir),
                'EMBER_GRAPH62_ASSETS': str(assets),
                'EMBER_CURRENT_SOURCE_MANIFEST': str(assets / 'current-source-manifest.json'),
            })
        if args.source_preparation != 'off':
            if args.mode != 'current':
                raise ValueError('source preparation requires current mode')
            env['EMBER_CURRENT_SOURCE_PREPARATION'] = args.source_preparation
        if args.operand_prefetch:
            if args.mode != 'current' or args.source_preparation != 'early' or not args.operand_loader_manifest:
                raise ValueError('operand prefetch requires early sources and qualified loader hook')
            env['EMBER_CURRENT_OPERAND_PREFETCH'] = '1'
        if args.source_process:
            if args.mode != 'current' or args.source_preparation != 'early':
                raise ValueError('CPU source process requires early sources')
            env['EMBER_CURRENT_SOURCE_PROCESS'] = '1'
        if args.qknorm_explicit_abi:
            if args.mode != 'current' or not args.batch_binding:
                raise ValueError('explicit QKNorm ABI requires current batch binding')
            env['EMBER_QKNORM_EXPLICIT_ABI'] = '1'
        if args.offline_abi_direct:
            if not args.offline_abi_program or not args.batch_binding:
                raise ValueError('direct ABI requires program and batch binding')
            env['EMBER_OFFLINE_ABI_DIRECT'] = '1'
        if args.offline_abi_program:
            if args.mode != 'current':
                raise ValueError('offline ABI requires current mode')
            env['EMBER_OFFLINE_ABI_PROGRAM'] = str(args.offline_abi_program)
            env['PYTHONPATH'] += ':' + str(args.offline_abi_program)
        if args.attention_resource_batch:
            if args.mode != 'current':
                raise ValueError('attention batch requires current mode')
            env['EMBER_ATTENTION_RESOURCE_BATCH'] = '1'
        if args.profile_graph is not None:
            if args.mode != 'current':
                raise ValueError('graph profiling requires current mode')
            env['EMBER_PROFILE_GRAPH_INDEX'] = str(args.profile_graph)
        if args.captured_push_function:
            env['EMBER_CURRENT_CAPTURED_PUSH_FUNCTION'] = '1'
        if args.batch_binding:
            env['EMBER_CURRENT_BATCH_BINDING'] = '1'
        if args.binary_catalog:
            env['EMBER_CURRENT_BINARY_CATALOG'] = '1'
        result['experiment_environment'] = {k:v for k,v in env.items() if k.startswith('EMBER_')}
        for directory in ('experiments', 'ember'):
            for path in (args.isolated / directory).glob('*.py'):
                result['sources'][str(path)] = sha(path)
        for path in (args.isolated / 'assets').glob('*'):
            if path.is_file(): result['sources'][str(path)] = sha(path)
        command = [sys.executable, '-m', 'sglang.launch_server',
                   '--model-path', str(args.model), '--tp-size', '4',
                   '--host', '127.0.0.1', '--port', str(args.port),
                   '--dtype', 'bfloat16', '--context-length', '256',
                   '--max-running-requests', '64', '--mem-fraction-static', '0.6',
                   '--disable-radix-cache', '--attention-backend', 'flashinfer',
                   '--cuda-graph-backend-decode', 'full',
                   '--cuda-graph-backend-prefill', 'disabled',
                   '--disable-cuda-graph-padding',
                   '--cuda-graph-max-bs-decode',
                   '64',
                   '--cuda-graph-bs-decode',
                   *map(str, range(1, 65)),
                   '--enforce-disable-flashinfer-allreduce-fusion',
                   '--cuda-graph-persistence', 'load' if args.mode == 'load' else 'save',
                   '--cuda-graph-persistence-config', str(config)]
        result['command'] = command
        started = time.monotonic()
        if args.staged_package:
            stager_log = (args.output / 'stager.log').open('w')
            stager = subprocess.Popen((
                sys.executable, str(args.isolated / 'experiments/stage_compact_archive.py'),
                str(args.staged_package), str(archive), str(args.output / 'archive.ready'),
                args.package_sha256, '541', '873042910',
                str(args.output / 'stage-receipt.json')),
                cwd=args.isolated, env={**env, 'CUDA_VISIBLE_DEVICES': ''},
                stdout=stager_log, stderr=subprocess.STDOUT)
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(
                command, cwd=args.worktree, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            result['server_pid'] = server.pid
            wait_ready(f'http://127.0.0.1:{args.port}', server,
                       started + args.startup_timeout, ready_path='/health',
                       poll_seconds=args.ready_poll_seconds)
        result['startup_seconds'] = time.monotonic() - started
        if stager is not None:
            result['stager_exit_code'] = stager.wait(timeout=10)
            stager_log.close()
            if result['stager_exit_code']:
                raise RuntimeError('compressed archive staging failed')
            result['staging'] = json.loads((args.output / 'stage-receipt.json').read_text())
            result['archive_file_count'] = result['staging']['files']
        bench_command = [
            sys.executable, str(benchmark),
            '--url', f'http://127.0.0.1:{args.port}',
            '--expected-hostname', socket.gethostname(),
            '--output', str(args.output / 'samehost'),
            '--concurrency', '1', '--runs', str(args.benchmark_runs),
            '--max-new-tokens', '64',
        ]
        if args.reference:
            bench_command.extend(['--reference', str(args.reference)])
        subprocess.run(bench_command, cwd=args.repo, env=env, check=True, timeout=180)
        result['serving_benchmark'] = json.loads(
            (args.output / 'samehost/summary.json').read_text())
        if not result['serving_benchmark']['all_outputs_match_reference']:
            raise ValueError('full-capture baseline differs from current graph output')
        profiles = [json.loads((args.output / f'profile-rank-{r}.json').read_text()) for r in range(4)]
        expected_profile_mode = 'capture' if args.mode == 'load' else args.mode
        if any(p['mode'] != expected_profile_mode or len(p['gpu_replay_ms']) != 140 for p in profiles):
            raise ValueError('common entry replay profiling incomplete')
        result['profile_replays_per_rank'] = [len(p['gpu_replay_ms']) for p in profiles]
        if args.mode == 'current':
            ranks = [json.loads((args.output / f'rank-{r}.json').read_text()) for r in range(4)]
            if any(r['full_model_capture_calls'] != 0 or len(r['graphs']) != 64 for r in ranks):
                raise ValueError('current all64 production incomplete')
            result['ranks'] = ranks
        result['status'] = 'validated-common-entry-benchmark'

    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if server is not None:
            stop_server(server)
            result['server_exit_code'] = server.returncode
        if stager is not None:
            if stager.poll() is None:
                stager.terminate()
            stager.wait(timeout=10)
            stager_log.close()
        wait_gpus_empty(args.gpus)
        if lease_kind == 'reservation':
            result['release'] = {'reservation_retained_for_user': True, 'job_stopped': True}
        else:
            result['release'] = json.loads(subprocess.check_output(
                ['scheduler', 'claim', 'release', lease_id], text=True))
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
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--mode', choices=('capture', 'current', 'load'), required=True)
    parser.add_argument('--existing-config', type=Path)
    parser.add_argument('--staged-package', type=Path)
    parser.add_argument('--package-sha256')
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=31884)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--benchmark-runs', type=int, default=5)
    parser.add_argument('--offline-abi-direct', action='store_true')
    parser.add_argument('--offline-abi-program', type=Path)
    parser.add_argument('--attention-resource-batch', action='store_true')
    parser.add_argument('--profile-graph', type=int, choices=range(64))
    parser.add_argument('--captured-push-function', action='store_true')
    parser.add_argument('--batch-binding', action='store_true')
    parser.add_argument('--binary-catalog', action='store_true')
    parser.add_argument('--ready-poll-seconds', type=float, default=1)
    parser.add_argument('--framework-source-manifest', type=Path)
    parser.add_argument('--operand-loader-manifest', type=Path)
    parser.add_argument('--operand-prefetch', action='store_true')
    parser.add_argument('--source-process', action='store_true')
    parser.add_argument('--qknorm-explicit-abi', action='store_true')
    parser.add_argument('--source-preparation', choices=('off', 'serial', 'overlap', 'early'), default='off')
    run(parser.parse_args())
