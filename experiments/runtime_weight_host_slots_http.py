"""Paired h20 HTTP LOAD for a four-slot reader/copy/H2D pipeline."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import runtime_four_startup_metrics as bench


ROOT = bench.ROOT
LEASE = 'r_290e9b0996604babaf0c69b75679336e'


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    bench.LEASE = LEASE
    bench.allocation()
    output.mkdir(parents=True)
    files = [ROOT / path for path in ('ember/distributed/worker.py', 'ember/weights/weight_pipeline.py',
        'ember/models/dense_tp.py', 'experiments/runtime_weight_host_slots_http.py')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output / 'identity.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
        'hashes': hashes, 'lease': LEASE, 'gpus': bench.GPUS}, indent=2))
    original = bench.command_and_env
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    rows = {}
    for name in ('baseline', 'host-pipeline-4'):
        def command_and_env(arm, directory, foundry_config=None, foundry_mode='load'):
            command, env, cwd = original(arm, directory, foundry_config, foundry_mode)
            env.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
                       EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
                       EMBER_MODEL_META_PREWARM='1', EMBER_MODEL_STAGE_PROFILE='1',
                       EMBER_WEIGHT_PROFILE='1')
            if name == 'host-pipeline-4':
                env.update(EMBER_WEIGHT_HOST_PIPELINE='1', EMBER_WEIGHT_HOST_SLOTS='4')
            (directory / 'phase_env.json').write_text(json.dumps({k: env.get(k) for k in (
                'CUDA_VISIBLE_DEVICES', 'EMBER_WORKER_CPU_THREADS', 'EMBER_WEIGHT_CPU_THREADS',
                'EMBER_WEIGHT_TRANSFER_OVERLAP', 'EMBER_EARLY_CUDA_INIT',
                'EMBER_MODEL_META_PREWARM', 'EMBER_WEIGHT_HOST_PIPELINE',
                'EMBER_WEIGHT_HOST_SLOTS')}, indent=2))
            return command, env, cwd
        bench.command_and_env = command_and_env
        rows[name] = bench.run_arm('ember', output / name, first_prompt, prompts)
        assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        print(json.dumps({'name': name, 'startup_seconds': rows[name]['startup_seconds'],
            'first_seconds': rows[name]['first']['seconds'],
            'four_tps': rows[name]['four']['tokens_per_second']}), flush=True)
    assert rows['baseline']['first']['text'] == rows['host-pipeline-4']['first']['text']
    assert [r['text'] for r in rows['baseline']['four']['requests']] == [
        r['text'] for r in rows['host-pipeline-4']['four']['requests']]
    (output / 'comparison.json').write_text(json.dumps({
        'passed': True,
        'startup_seconds': {k: v['startup_seconds'] for k, v in rows.items()},
        'first_seconds': {k: v['first']['seconds'] for k, v in rows.items()},
        'four_tps': {k: v['four']['tokens_per_second'] for k, v in rows.items()},
        'ready_memory_mib': {k: v['ready_memory_mib'] for k, v in rows.items()},
        'after_memory_mib': {k: v['after_memory_mib'] for k, v in rows.items()}}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
