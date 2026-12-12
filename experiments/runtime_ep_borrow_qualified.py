"""Repeat the matched EP borrow A/B after including the graph policy in archive identity."""
from pathlib import Path
import runtime_ep_borrow_collectives_ab as experiment

experiment.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-borrow-qualified-20261211')
experiment.ARCHIVE = experiment.OUT / 'archive-ep4-borrow'

if __name__ == '__main__':
    experiment.main()
