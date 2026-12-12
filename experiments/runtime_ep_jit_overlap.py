"""One fused EP LOAD with background same-shape MoE compilation."""
from pathlib import Path

import runtime_ep_long_output as run


run.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-jit-overlap-20261211')
run.GROUPS = (run.GROUPS[1],)
original_environment = run.base.environment


def environment():
    result = original_environment()
    result['EMBER_EP_JIT_OVERLAP'] = '1'
    return result


run.base.environment = environment
run.main()
