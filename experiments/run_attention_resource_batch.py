"""Pinned H20 attention resource batch comparison against current and LOAD."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import time

ROOT = Path('/home/kanascale/Ember')
RUN = ROOT / 'experiments/runs/batched-launch-20261203'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python'
LEASE = 'r_0c70802fe4674a34937157a188438088'


def main(name, explicit, mode):
    output = RUN / 'results' / name
    if output.exists():
        raise ValueError('output already exists')
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{RUN}:{ROOT}'
    command = [PYTHON, str(RUN / 'experiments/run_explicit_jit_load_comparison.py'),
        '--reservation-id', LEASE, '--gpus', '0', '1', '2', '3',
        '--repo', str(ROOT),
        '--foundry', str(ROOT / 'experiments/runs/compact-load-20261203/overlay'),
        '--isolated', str(RUN),
        '--layout', str(ROOT / 'experiments/runs/all-graph-call-trace-20261201-2028/save/archive/rank_0/region_layout.json'),
        '--adapter-dir', str(ROOT / 'experiments/runs/graph63-current-native-20261201/adapter-build-v2order'),
        '--model', '/home/kanascale/models/Qwen3-32B',
        '--worktree', str(RUN / 'sglang-snapshot'), '--mode', mode,
        '--output', str(output), '--port', '31918', '--startup-timeout', '120',
        '--ready-poll-seconds', '0.05',
        '--framework-source-manifest', str(RUN / 'performance-framework.json'),
        '--operand-loader-manifest', str(RUN / 'performance-loader.json'),
        '--reference', str(ROOT / 'experiments/runs/batch-qualified-recipe-20261202/results/run-20261202-precise-current-1/samehost/summary.json')]
    if mode == 'load':
        command.extend(['--existing-config', str(ROOT / 'experiments/runs/main-baseline-redo-20261203/results/capture-1/foundry.toml')])
    else:
        command.extend(['--captured-push-function', '--batch-binding', '--binary-catalog',
                        '--source-preparation', 'early', '--source-process'])
    if explicit:
        command.append('--attention-resource-batch')
    receipt = RUN / 'results' / f'{name}-invocation.json'
    receipt.write_text(json.dumps(dict(command=command, started=time.time()), indent=2))
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    summary = json.loads((output / 'summary.json').read_text())
    print(json.dumps(dict(name=name, startup_seconds=summary['startup_seconds'],
        outputs_match=summary['serving_benchmark']['all_outputs_match_reference'],
        throughput=summary['serving_benchmark']['medians_by_concurrency']['1']['output_tokens_per_second'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--explicit', action='store_true')
    parser.add_argument('--mode', choices=('current', 'load'), default='current')
    args = parser.parse_args()
    main(args.name, args.explicit, args.mode)
