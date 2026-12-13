"""One server-side Qwen3 TP4 LOAD and request probe for weight startup."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/kanascale/Ember')
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
RUNTIME = ROOT / 'experiments/runs/restore-native-pipeline-20261204/runtime-v4'
SOURCE_CONFIG = ROOT / 'experiments/runs/runtime-tokenizer-overlap-20261210/candidate-load/config.json'
GPUS = ('0', '1', '2', '3')
LEASE = 'r_5f0b304513544594b01e8b2e44daaef7'


def main(output):
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
    lease = next(row for row in state['my_allocations'] if row['id'] == LEASE)
    now = __import__('datetime').datetime.fromisoformat(state['now'])
    end = __import__('datetime').datetime.fromisoformat(lease['end'])
    assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == set(GPUS)
    assert (end - now).total_seconds() > 180
    assert state['monitor']['fresh'] and not any(state['monitor']['processes'][g] for g in GPUS)
    output.mkdir(parents=True)
    config_path = output / 'config.json'
    config_path.write_text(SOURCE_CONFIG.read_text())
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(GPUS), EMBER_EXPERIMENT_GPUS=','.join(GPUS),
               EMBER_NONFUSED_INIT_PLAN='1', EMBER_PREFILL_INIT_PLAN='1',
               EMBER_TOKENIZER_OVERLAP='1', EMBER_WEIGHT_PROFILE='1',
               PYTHONPATH=f'{ROOT}:{RUNTIME}',
               LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:' + env.get('LD_LIBRARY_PATH', ''),
               EMBER_BLAS_WORKSPACE_LIBRARY=str(ROOT / 'experiments/runs/blas-workspace-20261206/native-v2/ember_blas_workspace.so'))
    if os.environ.get('EMBER_WEIGHT_EARLY_READ') == '1':
        env['EMBER_WEIGHT_EARLY_READ'] = '1'
    if os.environ.get('EMBER_WORKER_CPU_THREADS'):
        env['EMBER_WORKER_CPU_THREADS'] = os.environ['EMBER_WORKER_CPU_THREADS']
    if os.environ.get('EMBER_WEIGHT_CPU_THREADS'):
        env['EMBER_WEIGHT_CPU_THREADS'] = os.environ['EMBER_WEIGHT_CPU_THREADS']
    if os.environ.get('EMBER_WEIGHT_TRANSFER_OVERLAP') == '1':
        env['EMBER_WEIGHT_TRANSFER_OVERLAP'] = '1'
    if os.environ.get('EMBER_EARLY_CUDA_INIT') == '1':
        env['EMBER_EARLY_CUDA_INIT'] = '1'
    if os.environ.get('EMBER_MODEL_META_PREWARM') == '1':
        env['EMBER_MODEL_META_PREWARM'] = '1'
    if os.environ.get('EMBER_MODEL_STAGE_PROFILE') == '1':
        env['EMBER_MODEL_STAGE_PROFILE'] = '1'
    files = [ROOT / path for path in ('ember/weights/weight_pipeline.py', 'ember/distributed/worker.py',
             'ember/models/adapter.py', 'ember/models/dense_tp.py',
             'ember/graphs/graph_manager.py',
             'ember/distributed/engine.py', 'ember/models/dense_tp.py', 'experiments/runtime_weight_path_probe.py')]
    identity = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'status': subprocess.check_output(['git', 'status', '--short'], text=True),
                'diff': subprocess.check_output(['git', 'diff', '--binary'], text=True),
                'hashes': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                'env': {k: env.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'EMBER_NONFUSED_INIT_PLAN',
                       'EMBER_PREFILL_INIT_PLAN', 'EMBER_TOKENIZER_OVERLAP', 'EMBER_WEIGHT_PROFILE',
                       'EMBER_WEIGHT_EARLY_READ', 'EMBER_WORKER_CPU_THREADS', 'EMBER_WEIGHT_CPU_THREADS',
                       'EMBER_WEIGHT_TRANSFER_OVERLAP', 'EMBER_EARLY_CUDA_INIT',
                       'EMBER_MODEL_META_PREWARM', 'EMBER_MODEL_STAGE_PROFILE')}, 'lease': LEASE}
    (output / 'identity.json').write_text(json.dumps(identity, indent=2))
    command = [PYTHON, str(ROOT / 'experiments/runtime_startup_pipeline_gpu.py'),
               '--child', str(config_path), str(output)]
    if os.environ.get('EMBER_WEIGHT_NUMA_NODE'):
        node = os.environ['EMBER_WEIGHT_NUMA_NODE']
        command = ['numactl', f'--cpunodebind={node}', f'--membind={node}', *command]
        identity['numa_node'] = node
        (output / 'identity.json').write_text(json.dumps(identity, indent=2))
    with (output / 'run.log').open('w') as log:
        started = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=420)
    ready = json.loads((output / 'ready.json').read_text()) if (output / 'ready.json').exists() else {}
    run = {'exit_code': result.returncode, 'wall_seconds': time.perf_counter()-started,
           'startup_seconds': ready.get('ready_monotonic', 0)-started if ready else None,
           'hashes_stable': identity['hashes'] == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    (output / 'run.json').write_text(json.dumps(run, indent=2))
    print(json.dumps(run), flush=True)
    assert result.returncode == 0 and run['hashes_stable']


if __name__ == '__main__':
    main(Path(sys.argv[1]))
