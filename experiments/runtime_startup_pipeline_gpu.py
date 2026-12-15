"""One matched Qwen3 TP4 SAVE/LOAD comparison for the non-fused InitPlan."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path('/home/kanascale/Ember')
PYTHON = Path('/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python')
RUNTIME = ROOT / 'experiments/runs/restore-native-pipeline-20261204/runtime-v4'
SOURCE_CONFIG = ROOT / 'experiments/runs/fixed-memory-matrix-20261209/b32/long_c64/ember/tp-config.json'
GPUS = tuple(os.environ.get('EMBER_EXPERIMENT_GPUS', '4,5,6,7').split(','))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def gpu_memory():
    rows = subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {row.split(',')[0].strip(): int(row.split(',')[1]) for row in rows.splitlines()}


def child(config_path, output, *, diagnostic=None):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine

    config = ParallelConfig(**json.loads(config_path.read_text()))
    engine = None
    result = {'mode': config.mode, 'passed': False}
    try:
        engine = DistributedEngine(config)
        ready = time.perf_counter()
        write(output / 'ready.json', {'ready_monotonic': ready})
        result['rank_startup'] = engine.rank_startup
        result['engine_startup_stages'] = engine.startup_stages
        result['ready_memory_mib'] = gpu_memory()
        result['graph_checks'] = engine.validate_graphs()
        assert all(tuple(g['batch'] for g in row['graphs']) == config.decode_plan.sizes
                   for row in result['graph_checks'])
        if config.mode == 'load':
            assert all(row['capture_calls'] == row['cuda_capture_calls'] == 0
                       for row in engine.rank_startup)
            if os.environ.get('EMBER_NONFUSED_INIT_PLAN') == '1':
                assert all(row['graph_materialize']['warmup_forward_calls'] == 0
                           for row in engine.rank_startup)
        if diagnostic is not None:
            diagnostic(engine, output)
        engine.tokenizer.eos_token_id = None
        prompts = [f'Explain CUDA Graph persistence in one sentence. {i}. ' * 24
                   for i in range(4)]
        first_started = time.perf_counter()
        first = engine.generate_many(prompts[:1], 32)
        result['first_request_seconds'] = time.perf_counter() - first_started
        result['first_tokens'] = [row['token_ids'] for row in first]
        engine.trim_kv_cache()
        began = time.perf_counter()
        replies = engine.generate_many(prompts, 32)
        result['generation_seconds'] = time.perf_counter() - began
        result['tokens'] = [row['token_ids'] for row in replies]
        result['tokens_per_second'] = sum(map(len, result['tokens'])) / result['generation_seconds']
        result['after_memory_mib'] = gpu_memory()
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        write(output / 'summary.json', result)


def main(output, claim, phase='decode', *, cleanup=True):
    assert ROOT.resolve() == Path.cwd().resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE_CONFIG.read_text())
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(GPUS), EMBER_EXPERIMENT_GPUS=','.join(GPUS),
               PYTHONPATH=f'{ROOT}:{RUNTIME}',
               LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:' + env.get('LD_LIBRARY_PATH', ''),
               EMBER_BLAS_WORKSPACE_LIBRARY=str(ROOT / 'experiments/runs/blas-workspace-20261206/native-v2/ember_blas_workspace.so'))
    if phase in ('prefill', 'slots', 'packed', 'tokenizer'):
        env['EMBER_NONFUSED_INIT_PLAN'] = '1'
        if phase in ('slots', 'packed', 'tokenizer'):
            env['EMBER_PREFILL_INIT_PLAN'] = '1'
    else:
        assert phase == 'decode'
    files = [ROOT / item for item in ('ember/execution/execution_backend.py', 'ember/graphs/graph_manager.py',
             'ember/distributed/worker.py', 'ember/distributed/engine.py', 'ember/distributed/config.py', 'ember/execution/execution_plan.py',
             'ember/weights/weight_pipeline.py', 'ember/weights/packed_weights.py',
             'experiments/runtime_startup_pipeline_gpu.py')]
    files += sorted(RUNTIME.rglob('*.so'))
    files += [Path(env['EMBER_BLAS_WORKSPACE_LIBRARY'])]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    identity_path = output / 'identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text())['hashes'] == hashes
    else:
        write(identity_path, {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
            text=True).strip(), 'status': subprocess.check_output(['git', 'status', '--short'], text=True),
            'diff': subprocess.check_output(['git', 'diff', '--binary'], text=True),
            'hashes': hashes, 'source_config': str(SOURCE_CONFIG)})
    active = None
    rows_path = output / 'runs.json'
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    runs = ([('baseline-load', 'load', False), ('candidate-load', 'load', True)]
            if phase in ('slots', 'tokenizer') else [('baseline-save', 'save', False),
                                      ('baseline-load', 'load', False),
                                      ('candidate-save', 'save', True),
                                      ('candidate-load', 'load', True)])
    try:
        for name, mode, candidate in runs:
            directory = output / name
            if (directory / 'summary.json').exists():
                assert json.loads((directory / 'summary.json').read_text())['passed']
                assert any(row['name'] == name and row['exit_code'] == 0 for row in rows)
                continue
            deadline = time.monotonic() + 30
            while True:
                state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
                assert state['monitor']['fresh'] and not state['monitor']['error']
                if not any(state['monitor']['processes'][gpu] for gpu in GPUS):
                    break
                assert time.monotonic() < deadline, 'GPU processes remained after the previous run'
                time.sleep(2)
            lease = next(row for row in state['my_allocations'] if row['id'] == claim)
            now = __import__('datetime').datetime.fromisoformat(state['now'])
            assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == set(GPUS)
            assert (__import__('datetime').datetime.fromisoformat(lease['end']) - now).total_seconds() > 180
            directory.mkdir()
            if phase == 'slots':
                archive = ROOT / 'experiments/runs/runtime-prefill-init-bind-20261209/candidate-archive'
            elif phase == 'tokenizer':
                archive = ROOT / 'experiments/runs/runtime-rank-packed-three-way-20261210/ember/baseline-archive'
            else:
                archive = output / ('candidate-archive' if candidate else 'baseline-archive')
            config = dict(source, mode=mode, archive=str(archive))
            if mode == 'save':
                config.pop('load_device_memory_budget_mib', None)
            config_path = directory / 'config.json'
            write(config_path, config)
            run_env = dict(env)
            if candidate:
                if phase == 'slots':
                    run_env['EMBER_WEIGHT_PREFETCH_SLOTS'] = '8'
                elif phase == 'packed':
                    run_env['EMBER_PACKED_WEIGHTS'] = '1'
                elif phase == 'tokenizer':
                    run_env['EMBER_TOKENIZER_OVERLAP'] = '1'
                else:
                    run_env['EMBER_PREFILL_INIT_PLAN' if phase == 'prefill'
                            else 'EMBER_NONFUSED_INIT_PLAN'] = '1'
            command = [str(PYTHON), str(ROOT / 'experiments/runtime_startup_pipeline_gpu.py'),
                       '--child', str(config_path), str(directory)]
            write(directory / 'command.json', {'argv': command,
                  'env': {k: run_env.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'EMBER_EXPERIMENT_GPUS', 'PYTHONPATH',
                      'LD_LIBRARY_PATH', 'EMBER_BLAS_WORKSPACE_LIBRARY', 'EMBER_NONFUSED_INIT_PLAN',
                      'EMBER_PREFILL_INIT_PLAN', 'EMBER_WEIGHT_PREFETCH_SLOTS',
                      'EMBER_PACKED_WEIGHTS', 'EMBER_TOKENIZER_OVERLAP')},
                  'allocation_id': claim})
            with (directory / 'run.log').open('w') as log:
                start = time.perf_counter()
                active = subprocess.Popen(command, cwd=ROOT, env=run_env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = active.wait(timeout=420)
                except subprocess.TimeoutExpired:
                    os.killpg(active.pid, signal.SIGKILL)
                    raise
            row = {'name': name, 'exit_code': code,
                   'wall_seconds': time.perf_counter() - start}
            ready = directory / 'ready.json'
            if ready.exists():
                row['startup_seconds'] = json.loads(ready.read_text())['ready_monotonic'] - start
            rows.append(row)
            write(output / 'runs.json', rows)
            print(json.dumps(row), flush=True)
            active = None
            assert code == 0, f'{name} failed; see {directory / "run.log"}'
        baseline = json.loads((output / 'baseline-load/summary.json').read_text())
        candidate = json.loads((output / 'candidate-load/summary.json').read_text())
        assert baseline['tokens'] == candidate['tokens']
        assert baseline['first_tokens'] == candidate['first_tokens']
        assert hashes == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        baseline_row = next(row for row in rows if row['name'] == 'baseline-load')
        candidate_row = next(row for row in rows if row['name'] == 'candidate-load')
        write(output / 'comparison.json', {'passed': True, 'runs': rows,
              'startup_delta_seconds': candidate_row['startup_seconds'] - baseline_row['startup_seconds'],
              'throughput': {'baseline': baseline['tokens_per_second'],
                             'candidate': candidate['tokens_per_second']},
              'first_request_seconds': {'baseline': baseline['first_request_seconds'],
                                        'candidate': candidate['first_request_seconds']},
              'ready_memory_mib': {'baseline': baseline['ready_memory_mib'],
                                   'candidate': candidate['ready_memory_mib']}})
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGKILL)
            active.wait()
        if cleanup and claim.startswith('c_'):
            subprocess.run(['scheduler', 'claim', 'release', claim], check=True)
        write(output / 'cleanup.json', {'allocation_released': claim if cleanup and claim.startswith('c_') else None,
              'gpu_processes': subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
                 '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()})


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        child(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'decode')
