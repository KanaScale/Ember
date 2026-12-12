"""Recheck the SGLang C16 comparison under the current GPU window."""
from pathlib import Path
import subprocess

import runtime_ep_concurrency_capacity_control as control

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-sglang-c16-repeat-20261212'
CLAIM = 'c_d6981e11ea3b47ab9be5fea3533d6e18'


def main():
    assert Path.cwd().resolve() == ROOT.resolve() and not OUT.exists()
    control.experiment.OUT = OUT
    control.experiment.CLAIM = CLAIM
    control.experiment.measure.LEASE = CLAIM
    try:
        control.experiment.measure.allocation()
        OUT.mkdir()
        before = control.experiment.identity()
        control.experiment.measure.write(OUT / 'identity_before.json', before)
        control.experiment.run_arm('sglang')
        after = control.experiment.identity()
        assert before == after
        control.experiment.measure.write(OUT / 'identity_after.json', after)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
