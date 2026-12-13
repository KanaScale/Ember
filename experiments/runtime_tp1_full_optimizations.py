"""TP1 startup with all applicable persisted prefill optimizations, except weight packing."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import runtime_single_gpu_startup as experiment

experiment.OUT = Path('/home/kanascale/Ember/experiments/runs/runtime-tp1-full-20261210-retry2')
experiment.LEASES = {'r_290e9b0996604babaf0c69b75679336e',
                     'r_171bbbe20dc94d8ab0f453b9438592e5'}
original_command = experiment.command_for
original_env = experiment.env_for


def command_for(arm, mode):
    argv = original_command(arm, mode)
    if arm == 'ember_modern':
        argv.extend(['--operator-resources',
                     '--prefill-decode-overlap', '--worker-prepare-overlap',
                     '--prefill-graphs', '--prefill-tail-graphs',
                     '--prefill-qkv-fusion', '--prefill-kv-only',
                     '--coalesce-prefill', '--prefill-token-relay', '--mixed-forward'])
    return argv


def env_for(arm, mode):
    env = original_env(arm, mode)
    if arm == 'ember_modern':
        env['EMBER_PREFILL_INIT_PLAN'] = '1'
        env['EMBER_PACKED_WEIGHTS'] = '0'
    return env


experiment.command_for = command_for
experiment.env_for = env_for


def main():
    if sys.argv[1:] == ['verify']:
        import runtime_tp1_verify
        runtime_tp1_verify.main()
        return
    if sys.argv[1:] == ['baseline']:
        experiment.OUT = experiment.OUT / 'baseline'
        old_archive = Path('/home/kanascale/Ember/experiments/runs/runtime-single-gpu-startup-20261210/ember_modern_archive')
        def baseline_command(arm, mode):
            argv = original_command(arm, mode)
            argv[argv.index('--archive') + 1] = str(old_archive)
            return argv
        experiment.command_for = baseline_command
        experiment.env_for = original_env
        experiment.run('ember_modern', 'load')
        return
    root = Path('/home/kanascale/Ember')
    out = experiment.OUT
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], cwd=root, text=True),
        'diff_sha256': subprocess.check_output(
            ['bash', '-lc', 'git diff | sha256sum'], cwd=root, text=True).split()[0],
        'production_sha256': subprocess.check_output(
            ['sha256sum', 'ember/distributed/config.py', 'ember/cli.py', 'ember/distributed/worker.py',
             'ember/execution/prefill_overlap.py', 'ember/graphs/prefill_graphs.py',
             'ember/distributed/worker_preparation.py'], cwd=root, text=True),
        'archive': str(out / 'ember_modern_archive'),
    }
    (out / 'identity_before.json').write_text(json.dumps(identity, indent=2) + '\n')
    for mode in (tuple(sys.argv[1:]) or ('save', 'load')):
        experiment.run('ember_modern', mode)
    (out / 'identity_after.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], cwd=root, text=True),
        'diff_sha256': subprocess.check_output(
            ['bash', '-lc', 'git diff | sha256sum'], cwd=root, text=True).split()[0],
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
