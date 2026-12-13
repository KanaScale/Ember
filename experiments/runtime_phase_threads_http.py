"""One paired Ember HTTP LOAD with phase-specific weight CPU threads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from runtime_four_startup_metrics import (ROOT, LEASE, GPUS, allocation,
    command_and_env as original_command_and_env, run_arm)
import runtime_four_startup_metrics as metrics


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    allocation()
    output.mkdir(parents=True)
    files = [ROOT / name for name in ('ember/distributed/worker.py', 'ember/weights/weight_pipeline.py',
        'ember/graphs/graph_manager.py', 'ember/models/adapter.py', 'ember/models/dense_tp.py',
        'experiments/runtime_phase_threads_http.py')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output / 'identity.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
        'hashes': hashes, 'gpus': GPUS, 'lease': LEASE}, indent=2))
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    rows = {}
    for name in ('baseline', 'weight8-service4'):
        def command_and_env(arm, directory, foundry_config=None, foundry_mode='load'):
            command, env, cwd = original_command_and_env(arm, directory, foundry_config, foundry_mode)
            env.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_TRANSFER_OVERLAP='1')
            if name == 'weight8-service4':
                env['EMBER_WEIGHT_CPU_THREADS'] = '8'
            (directory / 'phase_env.json').write_text(json.dumps({k: env.get(k) for k in (
                'CUDA_VISIBLE_DEVICES', 'EMBER_WORKER_CPU_THREADS', 'EMBER_WEIGHT_CPU_THREADS',
                'EMBER_WEIGHT_TRANSFER_OVERLAP')}, indent=2))
            return command, env, cwd
        metrics.command_and_env = command_and_env
        rows[name] = run_arm('ember', output / name, first_prompt, prompts)
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        print(json.dumps({'name': name, 'startup_seconds': rows[name]['startup_seconds'],
            'first_seconds': rows[name]['first']['seconds'],
            'four_tps': rows[name]['four']['tokens_per_second']}), flush=True)
    assert rows['baseline']['first']['text'] == rows['weight8-service4']['first']['text']
    assert [x['text'] for x in rows['baseline']['four']['requests']] == [
        x['text'] for x in rows['weight8-service4']['four']['requests']]
    (output / 'comparison.json').write_text(json.dumps({
        'passed': True,
        'startup_seconds': {k: x['startup_seconds'] for k, x in rows.items()},
        'first_seconds': {k: x['first']['seconds'] for k, x in rows.items()},
        'four_tps': {k: x['four']['tokens_per_second'] for k, x in rows.items()},
        'ready_memory_mib': {k: x['ready_memory_mib'] for k, x in rows.items()}}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
