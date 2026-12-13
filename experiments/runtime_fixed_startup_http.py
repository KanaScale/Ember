"""SAVE and HTTP LOAD the fixed startup path without startup switch variables."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import runtime_four_startup_metrics as bench


ROOT = bench.ROOT
LEASE = 'r_290e9b0996604babaf0c69b75679336e'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
FLAGS = dict(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
             EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_MODEL_STAGE_PROFILE='1')
REMOVED = ('EMBER_MODEL_META_PREWARM', 'EMBER_EXACT_CUTE_NORM', 'EMBER_EARLY_CUDA_INIT')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_contract(archive):
    data = json.loads((archive / 'rank_0/ember.json').read_text())
    return data['execution_resources']['contracts']['norm_dispatch']


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve() and not output.exists()
    bench.LEASE = LEASE
    bench.allocation()
    output.mkdir(parents=True)
    archive = output / 'archive'
    base = json.loads(bench.EMBER_CONFIG.read_text())
    save_config = dict(base, mode='save', archive=str(archive))
    save_config.pop('load_device_memory_budget_mib', None)
    load_config = dict(base, mode='load', archive=str(archive))
    save = output / 'save'
    save.mkdir()
    (save / 'config.json').write_text(json.dumps(save_config, indent=2))
    load_path = output / 'load-config.json'
    load_path.write_text(json.dumps(load_config, indent=2))
    files = [ROOT / name for name in ('ember/models/exact_cute_norm.py',
        'ember/models/prepared_norm.py', 'ember/models/dense_tp.py',
        'ember/distributed/worker.py', 'ember/graphs/graph_manager.py',
        'experiments/runtime_fixed_startup_http.py')]
    hashes = {str(path): sha(path) for path in files}
    (output / 'identity.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
        'hashes': hashes, 'lease': LEASE}, indent=2))
    original = bench.command_and_env
    _, env, _ = original('ember', save)
    env.update(FLAGS)
    assert all(name not in env for name in REMOVED)
    command = [PYTHON, str(ROOT / 'experiments/runtime_startup_pipeline_gpu.py'),
               '--child', str(save / 'config.json'), str(save)]
    with (save / 'run.log').open('w') as log:
        began = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=600)
    summary = json.loads((save / 'summary.json').read_text()) if (save / 'summary.json').exists() else {}
    (save / 'run.json').write_text(json.dumps({'exit_code': result.returncode,
        'seconds': time.perf_counter() - began, 'passed': summary.get('passed')}, indent=2))
    assert result.returncode == 0 and summary['passed']
    assert all('model_meta_prewarm' in row['stages'] for row in summary['rank_startup'])
    bench.wait_empty()
    contract = norm_contract(archive)
    assert contract['version'] == 2 and contract['binding'] == 'direct-installed-cute-functions-v1'

    def environment(arm, directory, foundry_config=None, foundry_mode='load'):
        argv, arm_env, cwd = original(arm, directory, foundry_config, foundry_mode)
        argv[argv.index('--config') + 1] = str(load_path)
        arm_env.update(FLAGS)
        assert all(name not in arm_env for name in REMOVED)
        (directory / 'phase_env.json').write_text(json.dumps({k: arm_env.get(k)
            for k in ('CUDA_VISIBLE_DEVICES', *FLAGS, *REMOVED)}, indent=2))
        return argv, arm_env, cwd

    bench.command_and_env = environment
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    row = bench.run_arm('ember', output / 'load', first_prompt, prompts)
    def disabled_environment(arm, directory, foundry_config=None, foundry_mode='load'):
        argv, arm_env, cwd = original(arm, directory, foundry_config, foundry_mode)
        arm_env.update(FLAGS, EMBER_MODEL_META_PREWARM='0', EMBER_EXACT_CUTE_NORM='0')
        (directory / 'phase_env.json').write_text(json.dumps({k: arm_env.get(k)
            for k in ('CUDA_VISIBLE_DEVICES', *FLAGS, *REMOVED)}, indent=2))
        return argv, arm_env, cwd
    bench.command_and_env = disabled_environment
    disabled = bench.run_arm('ember', output / 'disabled', first_prompt, prompts)
    disabled_stages = json.loads((output / 'disabled/evidence/startup.json').read_text())
    assert all('model_meta_prewarm' not in r['stages']
               for r in disabled_stages['execution']['rank_startup'])
    assert norm_contract(Path(base['archive']))['version'] == 1
    assert row['first']['text'] == disabled['first']['text']
    assert [r['text'] for r in row['four']['requests']] == [
        r['text'] for r in disabled['four']['requests']]
    reference = json.loads((ROOT / 'experiments/runs/runtime-startup-switch-stability-20261210'
                            / 'round_00/11/summary.json').read_text())
    assert row['first']['text'] == reference['first']['text']
    assert [r['text'] for r in row['four']['requests']] == [
        r['text'] for r in reference['four']['requests']]
    assert row['ready_memory_mib'] == reference['ready_memory_mib']
    assert row['after_memory_mib'] == reference['after_memory_mib']
    assert disabled['ready_memory_mib'] == row['ready_memory_mib']
    assert disabled['after_memory_mib'] == row['after_memory_mib']
    assert hashes == {str(path): sha(path) for path in files}
    (output / 'comparison.json').write_text(json.dumps({
        'passed': True, 'norm_contract': contract,
        'save_seconds': json.loads((save / 'run.json').read_text())['seconds'],
        'ready_seconds': row['startup_seconds'], 'first_seconds': row['first']['seconds'],
        'four_tps': row['four']['tokens_per_second'],
        'ready_memory_mib': row['ready_memory_mib'],
        'after_memory_mib': row['after_memory_mib'],
        'load_capture_calls': row['load_capture_calls'],
        'disabled_ready_seconds': disabled['startup_seconds'],
        'disabled_first_seconds': disabled['first']['seconds'],
        'disabled_four_tps': disabled['four']['tokens_per_second'],
        'disabled_capture_calls': disabled['load_capture_calls']}, indent=2))
    print(json.dumps({'ready_seconds': row['startup_seconds'],
        'first_seconds': row['first']['seconds'],
        'four_tps': row['four']['tokens_per_second'],
        'disabled_ready_seconds': disabled['startup_seconds'],
        'disabled_first_seconds': disabled['first']['seconds'],
        'disabled_four_tps': disabled['four']['tokens_per_second']}), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
