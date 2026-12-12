"""Pair final four-slot and sixteen-slot C4 LOADs under one source tree."""
from pathlib import Path
import json
import subprocess

import runtime_ep_concurrency_three_way as experiment

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-c4-final-pair-20261212'
CLAIM = 'c_dad72a37b77540b9b0d2876af00fcd91'
ARCHIVES = {
    'four': ROOT / 'experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2',
    'sixteen': ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16',
}
original_command = experiment.command


def command(arm, output):
    argv = original_command(arm, output)
    argv[argv.index('--max-batch') + 1] = '4' if output.parent.name == 'four' else '16'
    return argv


def main():
    assert Path.cwd().resolve() == ROOT.resolve() and not OUT.exists()
    experiment.measure.LEASE = CLAIM
    experiment.CLAIM = CLAIM
    experiment.command = command
    try:
        experiment.measure.allocation()
        OUT.mkdir()
        before = experiment.identity()
        experiment.measure.write(OUT / 'identity_before.json', before)
        summaries = {}
        for label, archive in ARCHIVES.items():
            assert (archive / 'complete.json').is_file()
            experiment.OUT = OUT / label
            experiment.OUT.mkdir()
            experiment.measure.ARCHIVE = archive
            experiment.run_arm('ember')
            current = experiment.identity()
            assert {k: v for k, v in current.items() if k != 'archive_complete_sha256'} == {
                k: v for k, v in before.items() if k != 'archive_complete_sha256'}
            summaries[label] = json.loads((experiment.OUT / 'ember/summary.json').read_text())
        a = summaries['four']['scenarios']['4']
        b = summaries['sixteen']['scenarios']['4']
        audit = {'four_tps': a['tokens_per_second'], 'sixteen_tps': b['tokens_per_second'],
                 'exact_outputs': sum(x['output'] == y['output']
                                      for x, y in zip(a['requests'], b['requests'])),
                 'requests': len(a['requests'])}
        assert audit['exact_outputs'] == audit['requests'] == 4
        experiment.measure.write(OUT / 'audit.json', audit)
        experiment.measure.write(OUT / 'identity_after.json', experiment.identity())
        print(json.dumps(audit), flush=True)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
