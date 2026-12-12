"""Diagnostic one LOAD of the existing fused EP archive."""
from pathlib import Path

import runtime_ep_long_output as run


run.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-warmup-profile-20261211')
run.GROUPS = (run.GROUPS[1],)
original_environment = run.base.environment


def environment():
    result = original_environment()
    result['EMBER_EP_WARMUP_PROFILE_DIR'] = str(run.OUT / 'profiles')
    return result


run.base.environment = environment
run.main()
