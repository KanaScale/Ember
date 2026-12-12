"""Repeat the anomalous C4 result with the retained adaptive policy."""
from pathlib import Path
import runtime_ep_http_adaptive as experiment

experiment.trial.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-http-adaptive-v2-20261212')
experiment.trial.CLAIM = 'c_d76bde28fe244874824288c946fe55f5'

if __name__ == '__main__':
    experiment.trial.main()
