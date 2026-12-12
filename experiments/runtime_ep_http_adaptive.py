"""Qualified EP16 LOAD with a 5 ms base and burst-only extension."""
from pathlib import Path
import runtime_ep_http_window10 as trial

trial.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-http-adaptive-v1-20261212')
trial.CLAIM = 'c_312aa0ce16ac44d9bbabd501bac427cc'


def command(arm, output):
    argv = trial.old_command(arm, output)
    argv[argv.index('--max-batch') + 1] = '16'
    argv[argv.index('--admission-window-ms') + 1] = '5'
    return argv


trial.command = command

if __name__ == '__main__':
    trial.main()
