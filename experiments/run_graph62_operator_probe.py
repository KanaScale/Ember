"""One bounded TP4 startup to validate batch-2 current operator lowering."""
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


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    if args.output.exists() or len(set(args.gpus)) != 4:
        raise ValueError('new output directory and four distinct GPUs required')
    lease_id = args.reservation_id or args.claim_id
    lease_kind = 'reservation' if args.reservation_id else 'claim'
    lease = allocation(lease_id, args.gpus, lease_kind)
    end = datetime.fromisoformat(lease['end'])
    if (end - datetime.now(end.tzinfo)).total_seconds() < args.startup_timeout + (args.controlled_timeout if args.controlled_reference else 0) + 120:
        raise TimeoutError('insufficient lease time for startup and cleanup')
    graph_index = int(os.environ.get('EMBER_GRAPH_INDEX', '62'))
    if graph_index not in (62, 56, 25, 0):
        raise ValueError('unsupported current operator graph index')
    batch_size = 64 - graph_index
    expected_operator_nodes = 705 if graph_index in (25, 0) else 769
    result = {'status': 'started', 'lease_id': lease_id,
              'allocation_kind': lease_kind,
              'lease_start': lease['start'], 'lease_end': lease['end'],
              'gpus': args.gpus, 'batch_size': batch_size,
              'graph_index': graph_index,
              'full_model_graph_built': False, 'model_output_validated': False,
              'sources': {}}
    server = None
    patched_worker = None
    handlers = {}
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[number] = signal.getsignal(number)
            signal.signal(number, lambda n, _: (_ for _ in ()).throw(
                KeyboardInterrupt(f'signal {n}')))
        fixed = {
            args.worktree / 'python/sglang/srt/model_executor/model_runner.py':
                'bcfa5d068eca382c512b5509c5d80aa812029e4814f4675005f4abfe07f1c449',
            args.worktree / 'python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py':
                '627829047fb62295235ca643d95bd11d72b39544e8740b566eab7368aee4b683',
            args.foundry / 'foundry/ops.cpython-312-x86_64-linux-gnu.so':
                ('804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8'
                 if (graph_index == 56 and os.environ.get('EMBER_GRAPH62_FULL_GRAPH') == '1') or os.environ.get('EMBER_CURRENT_SOURCE_MANIFEST')
                 else 'f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f'),
        }
        for path, expected in fixed.items():
            actual = _sha(path)
            if actual != expected:
                raise ValueError(f'qualified source changed: {path}')
            result['sources'][str(path)] = actual
        for path in (args.isolated / 'experiments/graph63_live_owner_probe.py',
                     args.isolated / 'experiments/graph62_current_operator_probe.py',
                     args.isolated / 'experiments/graph63_current_operator_lowering.py',
                     args.graph, args.recipe, args.missing_recipe, args.layout,
                     args.adapter_dir / 'ember_gemm_resource_view.so'):
            result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') == '1':
            path = args.isolated / 'experiments/graph62_shape2_plan.py'
            result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_GRAPH25_CURRENT_PULL') == '1':
            for path in (args.isolated / 'experiments/graph25_current_pull.py',
                         Path(os.environ['EMBER_GRAPH25_PULL_SOURCE'])):
                result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_GRAPH25_FULL_GRAPH') == '1':
            if graph_index not in (25, 0) or os.environ.get('EMBER_GRAPH25_CURRENT_PULL') != '1' or os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') != '1':
                raise ValueError('batch39 full graph requires current pull and plan')
            for path in list((args.isolated / 'experiments').glob('graph*current*.py')) + list((args.isolated / 'ember').glob('*.py')) + list(Path(os.environ['EMBER_GRAPH62_ASSETS']).glob(f'*offsets-{graph_index}.json')):
                result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_GRAPH62_ATTENTION_PACKET') == '1':
            if graph_index != 62:
                raise ValueError('batch-8 attention packet is not qualified')
            if os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') != '1':
                raise ValueError('batch-2 attention packet requires current shape plan')
            for path in (args.isolated / 'experiments/graph62_current_attention_probe.py',
                         args.isolated / 'ember/research/graph62_attention_packet.py',
                         args.isolated / 'experiments/graph62_flashinfer_packet.cu',
                         Path(os.environ['EMBER_GRAPH62_ATTENTION_OFFSETS']),
                         Path(os.environ['EMBER_GRAPH62_PACKET_LIBRARY'])):
                result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_GRAPH62_FULL_GRAPH') == '1':
            if graph_index == 25:
                raise ValueError('batch-39 full graph not yet implemented')
            if os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') != '1':
                raise ValueError('batch-2 full graph requires current shape plan')
            for path in (args.isolated / 'experiments/graph62_current_full_probe.py',
                         args.isolated / 'experiments/graph63_current_norm_lowering.py',
                         args.isolated / 'experiments/graph63_current_attention_lowering.py',
                         args.isolated / 'experiments/graph63_current_tail_lowering.py',
                         args.isolated / 'experiments/graph63_current_tail_functions.py',
                         args.isolated / 'experiments/graph63_current_full_graph.py',
                         args.isolated / 'ember/research/current_v2_sections.py',
                         args.isolated / 'ember/research/graph63_distributed_push.py',
                         args.isolated / 'ember/research/graph8_current_memsets.py',
                         Path(os.environ['EMBER_GRAPH62_ASSETS']) / f'norm-offsets-{graph_index}.json',
                         Path(os.environ['EMBER_GRAPH62_ASSETS']) / f'tail-offsets-{graph_index}.json'):
                result['sources'][str(path)] = _sha(path)
            if graph_index == 56:
                path = Path(os.environ['EMBER_GRAPH62_ASSETS']) / 'graph8-memset-layout.json'
                result['sources'][str(path)] = _sha(path)
        if os.environ.get('EMBER_CURRENT_SOURCE_MANIFEST'):
            for path in (args.isolated / 'experiments/current_graph_sources.py', Path(os.environ['EMBER_CURRENT_SOURCE_MANIFEST'])):
                result['sources'][str(path)] = _sha(path)
            for path in Path(os.environ['EMBER_GRAPH62_ASSETS']).glob('*'):
                if path.is_file(): result['sources'][str(path)] = _sha(path)
        if subprocess.check_output(
                ['git', '-C', str(args.worktree), 'rev-parse', 'HEAD'],
                text=True).strip() != 'b8eab207d843333be3a5a6739678dd59fe47e89a':
            raise ValueError('SGLang base commit changed')
        config = args.output / 'foundry.toml'
        config.write_text(
            'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{(args.output / "archive").resolve()}"\n')
        assert_port_free(args.port)
        env = os.environ.copy()
        env.update({
            'CUDA_VISIBLE_DEVICES': ','.join(args.gpus),
            'PYTHONPATH': ':'.join((str(args.worktree / 'python'),
                                   str(args.foundry), str(args.isolated),
                                   str(args.repo))),
            'EMBER_GRAPH63_STATIC_PREP_SMOKE': '1',
            'EMBER_GRAPH63_LIVE_OWNER_PROBE': '1',
            'EMBER_GRAPH62_OPERATOR_ONLY': '1',
            'EMBER_GRAPH63_PROBE_DIR': str(args.output),
            'EMBER_GRAPH63_SHARED_LAYOUT': str(args.layout),
            'EMBER_GRAPH62_REPRESENTATIVE_GRAPH': str(args.graph),
            'EMBER_GRAPH62_OPERATOR_RECIPE': str(args.recipe),
            'EMBER_GRAPH62_MISSING_RECIPE': str(args.missing_recipe),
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
            'PYTORCH_CUDA_ALLOC_CONF':
                'pinned_use_cuda_host_register:True,pinned_num_register_threads:8',
        })
        if args.controlled_reference:
            if os.environ.get('EMBER_MULTI_CURRENT_SERVING') != '1':
                raise ValueError('controlled suite requires current serving bridge')
            from experiments.prepare_sglang_batch_diagnostic import patch
            worker = args.worktree / 'python/sglang/srt/managers/tp_worker.py'
            patch(worker, source_sha256='973ffa5f5edd6acadde144c82a79708e172ee1da1ed18f156f57ae4545b5ec34')
            patched_worker = worker
            env['EMBER_BATCH_DIAGNOSTIC'] = 'shape'
            result['sources'][str(worker)] = _sha(worker)
            result['sources'][str(args.repo / 'experiments/sglang_controlled_suite.py')] = _sha(args.repo / 'experiments/sglang_controlled_suite.py')
            result['sources'][str(args.controlled_reference / 'measure/summary.json')] = _sha(args.controlled_reference / 'measure/summary.json')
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
        if args.controlled_reference:
            command.append('--enable-tokenizer-batch-encode')
        started = time.monotonic()
        with (args.output / 'server.log').open('w') as log:
            server = subprocess.Popen(command, cwd=args.worktree, env=env,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            wait_ready(f'http://127.0.0.1:{args.port}', server,
                       started + args.startup_timeout, ready_path='/health')
        result['startup_seconds'] = time.monotonic() - started
        ranks = [json.loads((args.output / f'rank-{rank}.json').read_text())
                 for rank in range(4)]
        result['ranks'] = ranks
        if os.environ.get('EMBER_MULTI_CURRENT_GRAPHS') == '1':
            expected_indices = tuple(int(x) for x in os.environ.get('EMBER_CURRENT_GRAPH_INDICES', '0,25').split(','))
            expected_switches = tuple(int(x) for x in os.environ.get('EMBER_CURRENT_SWITCH_BATCHES', '64,39,64,39').split(','))
            for row in ranks:
                if (row.get('status') != 'shared-current-graphs-output-validated'
                        or row.get('full_model_capture_calls') != 0
                        or row.get('registered_pull_rows') != 129 * sum(i <= 25 for i in expected_indices)
                        or [x['batch_size'] for x in row.get('graphs', [])] != [64-i for i in expected_indices]
                        or [x['batch_size'] for x in row.get('switches', [])] != list(expected_switches)
                        or not all(x['allclose'] for x in row['switches'])):
                    raise ValueError('shared current graph output incomplete')
            result.update(status='four-rank-shared-current-graphs-output-validated',
                          full_model_graph_built=True, model_output_validated=True)
            if args.controlled_reference:
                subprocess.run([sys.executable, str(args.repo / 'experiments/sglang_controlled_suite.py'),
                    '--url', f'http://127.0.0.1:{args.port}', '--expected-hostname', socket.gethostname(),
                    '--output', str(args.output / 'measure'), '--runs', '1', '--suite', 'tp4-boundary'],
                    check=True, timeout=args.controlled_timeout)
                from experiments.analyze_sglang_controlled_suite import read_arm
                actual, stats = read_arm(args.output)
                expected, _ = read_arm(args.controlled_reference)
                result['controlled_suite'] = stats
                differences = [key for key in actual.keys() | expected.keys()
                               if actual.get(key) != expected.get(key)]
                result['controlled_differences'] = differences
                usage = [json.loads((args.output / f'serving-rank-{rank}.json').read_text())
                         for rank in range(4)]
                result['serving_usage'] = usage
                if differences or any(x['full_model_capture_calls'] != 0
                    or not {'38', '39', '64'} <= x['replay_counts'].keys() for x in usage):
                    raise ValueError('current multi-graph serving output/coverage failed')
                result['status'] = 'four-rank-current-multigraph-serving-validated'
            return
        accepted = ('current-operator-parameters-validated',
                    'current-full-graph-output-validated')
        if any(row.get('status') not in accepted
               or row.get('batch_size') != batch_size
               or row.get('graph_index') != graph_index
               or row.get('current_nodes') != expected_operator_nodes
               or row.get('native_functions') != expected_operator_nodes
               or row.get('full_model_capture_calls') != 0 for row in ranks):
            raise ValueError('batch-2 current operator lowering incomplete')
        if os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') == '1':
            if any(row.get('batch2_plan', {}).get('batch_size') != batch_size
                   or row['batch2_plan'].get('num_wrappers') != 1
                   or row['batch2_plan'].get('plan_words') != 15
                   or row['batch2_plan'].get('full_model_capture_calls') != 0
                   for row in ranks):
                raise ValueError('four-rank batch-2 attention plan incomplete')
            result['status'] = f'four-rank-batch{batch_size}-plan-validated'
            if os.environ.get('EMBER_GRAPH62_ATTENTION_PACKET') == '1':
                if any(row.get('batch2_attention', {}).get('packets') != 64
                       or row['batch2_attention'].get('local_attention_nodes') != 128
                       or row['batch2_attention'].get('semantic_matches') != 64
                       or row['batch2_attention'].get('full_model_capture_calls') != 0
                       for row in ranks):
                    raise ValueError('four-rank batch-2 attention packets incomplete')
                result['status'] = 'four-rank-batch2-attention-packets-validated'
        else:
            result['status'] = 'four-rank-current-operator-parameters-validated'
        if os.environ.get('EMBER_GRAPH62_FULL_GRAPH') == '1':
            if any(row.get('status') != 'current-full-graph-output-validated'
                   or row.get('full_graph', {}).get('native_graph_built') is not True
                   or row['full_graph'].get('nodes') != (1159 if graph_index == 62 else 1223)
                   or row['full_graph'].get('functions') != 1158
                   or row['full_graph'].get('output_shape') != [batch_size, 151936]
                   or row['full_graph'].get('allclose_atol_0_05_rtol_0_005') is not True
                   or row['full_graph'].get('full_model_capture_calls') != 0
                   for row in ranks):
                raise ValueError('four-rank batch-2 full graph/output incomplete')
            result['full_model_graph_built'] = True
            result['model_output_validated'] = True
            result['status'] = f'four-rank-batch{batch_size}-full-graph-output-validated'
        if os.environ.get('EMBER_GRAPH25_CURRENT_PULL') == '1':
            for row in ranks:
                pull = row.get('current_pull', {})
                if (pull.get('nodes') != 129 or pull.get('functions') != 129
                        or pull.get('registered_rows') != 129
                        or pull.get('local_rows_match') is not True
                        or pull.get('full_model_capture_calls') != 0):
                    raise ValueError('batch39 current pull binding incomplete')
            result['status'] = 'four-rank-batch39-current-pull-validated'
        if os.environ.get('EMBER_GRAPH25_FULL_GRAPH') == '1':
            for row in ranks:
                full = row.get('full_graph', {})
                if (full.get('nodes') != (1098 if graph_index == 0 else 1095) or full.get('functions') != (1097 if graph_index == 0 else 1094)
                        or full.get('output_shape') != [batch_size, 151936]
                        or full.get('native_graph_built') is not True
                        or full.get('allclose_atol_0_05_rtol_0_005') is not True
                        or full.get('full_model_capture_calls') != 0):
                    raise ValueError('batch39 full graph output incomplete')
            result.update(full_model_graph_built=True, model_output_validated=True,
                          status=f'four-rank-batch{batch_size}-full-graph-output-validated')

    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if server is not None:
            stop_server(server)
            result['server_exit_code'] = server.returncode
        if patched_worker is not None:
            from experiments.prepare_sglang_batch_diagnostic import patch
            patch(patched_worker, restore=True,
                  source_sha256='973ffa5f5edd6acadde144c82a79708e172ee1da1ed18f156f57ae4545b5ec34')
        wait_gpus_empty(args.gpus)
        cleanup = (['scheduler', 'reserve', 'cancel', lease_id]
                   if lease_kind == 'reservation' else
                   ['scheduler', 'claim', 'release', lease_id])
        if lease_kind == 'reservation' and args.keep_reservation:
            result['release'] = {'id': lease_id, 'reservation_retained_for_user': True, 'job_stopped': True}
        else:
            result['release'] = json.loads(subprocess.check_output(cleanup, text=True))
        if args.output.exists():
            (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        for number, handler in handlers.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument('--reservation-id')
    leases.add_argument('--claim-id')
    parser.add_argument('--gpus', nargs=4, required=True)
    for name in ('worktree', 'repo', 'foundry', 'isolated', 'graph', 'recipe',
                 'missing_recipe', 'layout', 'adapter_dir', 'model', 'output'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--port', type=int, default=31885)
    parser.add_argument('--startup-timeout', type=int, default=420)
    parser.add_argument('--controlled-reference', type=Path)
    parser.add_argument('--controlled-timeout', type=int, default=600)
    parser.add_argument('--keep-reservation', action='store_true', help='Preserve an explicitly user-managed reservation after stopping the job')
    run(parser.parse_args())
