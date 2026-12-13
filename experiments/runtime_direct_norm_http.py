"""New SAVE, then paired LOAD with an archive-owned direct norm binary."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import runtime_four_startup_metrics as bench


ROOT = bench.ROOT
LEASE = 'r_290e9b0996604babaf0c69b75679336e'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
CACHED_NORM = Path('/home/kanascale/.cache/flashinfer/0.7.4/90a/cached_ops/norm/norm.so')


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    bench.LEASE = LEASE
    bench.allocation()
    output.mkdir(parents=True)
    archive = output / 'candidate-archive'
    library = output / 'norm-save.so'
    load_library = archive / 'norm.so'
    shutil.copy2(CACHED_NORM, library)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    base = json.loads(bench.EMBER_CONFIG.read_text())
    save_config = dict(base, archive=str(archive), mode='save')
    save_config.pop('load_device_memory_budget_mib', None)
    load_config = dict(base, archive=str(archive), mode='load')
    save = output / 'candidate-save'
    save.mkdir()
    (save / 'config.json').write_text(json.dumps(save_config, indent=2))
    load_path = output / 'candidate-load-config.json'
    load_path.write_text(json.dumps(load_config, indent=2))
    files = [ROOT / name for name in ('ember/models/prepared_norm.py',
        'ember/models/dense_tp.py', 'ember/distributed/worker.py', 'ember/graphs/graph_manager.py',
        'experiments/runtime_direct_norm_http.py')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output / 'identity.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
        'hashes': hashes, 'norm_library_sha256': digest, 'lease': LEASE,
        'base_config': str(bench.EMBER_CONFIG)}, indent=2))
    original = bench.command_and_env
    def environment(arm, directory, foundry_config=None, foundry_mode='load'):
        command, env, cwd = original(arm, directory, foundry_config, foundry_mode)
        env.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
                   EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
                   EMBER_MODEL_META_PREWARM='1', EMBER_MODEL_STAGE_PROFILE='1')
        if arm == 'ember' and direct:
            env.update(EMBER_NORM_DIRECT_LIBRARY=str(load_library),
                       EMBER_NORM_DIRECT_SHA256=digest)
            if command[:3] == [PYTHON, '-m', 'benchmarks.ember_server']:
                command[command.index('--config') + 1] = str(load_path)
        (directory / 'phase_env.json').write_text(json.dumps({k: env.get(k) for k in (
            'CUDA_VISIBLE_DEVICES', 'EMBER_WORKER_CPU_THREADS', 'EMBER_WEIGHT_CPU_THREADS',
            'EMBER_WEIGHT_TRANSFER_OVERLAP', 'EMBER_EARLY_CUDA_INIT',
            'EMBER_MODEL_META_PREWARM', 'EMBER_NORM_DIRECT_LIBRARY',
            'EMBER_NORM_DIRECT_SHA256')}, indent=2))
        return command, env, cwd

    direct = True
    _, env, _ = original('ember', save)
    env.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
               EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
               EMBER_MODEL_META_PREWARM='1', EMBER_MODEL_STAGE_PROFILE='1',
               EMBER_NORM_DIRECT_LIBRARY=str(library), EMBER_NORM_DIRECT_SHA256=digest)
    command = [PYTHON, str(ROOT / 'experiments/runtime_startup_pipeline_gpu.py'),
               '--child', str(save / 'config.json'), str(save)]
    with (save / 'run.log').open('w') as log:
        began = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=600)
    summary = json.loads((save / 'summary.json').read_text()) if (save / 'summary.json').exists() else {}
    (save / 'run.json').write_text(json.dumps({'exit_code': result.returncode,
        'wall_seconds': time.perf_counter() - began, 'passed': summary.get('passed'),
        'hashes_stable': hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files}}, indent=2))
    assert result.returncode == 0 and summary['passed']
    bench.wait_empty()
    shutil.move(library, load_library)
    assert digest == hashlib.sha256(load_library.read_bytes()).hexdigest()

    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    rows = {}
    bench.command_and_env = environment
    for name in ('baseline', 'direct-norm'):
        direct = name == 'direct-norm'
        rows[name] = bench.run_arm('ember', output / name, first_prompt, prompts)
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        print(json.dumps({'name': name, 'startup_seconds': rows[name]['startup_seconds'],
            'first_seconds': rows[name]['first']['seconds'],
            'four_tps': rows[name]['four']['tokens_per_second']}), flush=True)
    assert rows['baseline']['first']['text'] == rows['direct-norm']['first']['text']
    assert [r['text'] for r in rows['baseline']['four']['requests']] == [
        r['text'] for r in rows['direct-norm']['four']['requests']]
    (output / 'comparison.json').write_text(json.dumps({
        'passed': True, 'save_seconds': json.loads((save / 'run.json').read_text())['wall_seconds'],
        'startup_seconds': {k: v['startup_seconds'] for k, v in rows.items()},
        'first_seconds': {k: v['first']['seconds'] for k, v in rows.items()},
        'four_tps': {k: v['four']['tokens_per_second'] for k, v in rows.items()},
        'ready_memory_mib': {k: v['ready_memory_mib'] for k, v in rows.items()},
        'after_memory_mib': {k: v['after_memory_mib'] for k, v in rows.items()}}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
