"""Long-output and live-memory run for the retained EP startup mode."""
from pathlib import Path

import runtime_ep_request_memory as run


ROOT = Path('/home/kanascale/Ember')
run.OUT = ROOT / 'experiments/runs/ep-eager-prefill-memory-20261211'
run.GROUPS = ((
    'eager-prefill',
    ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused',
    True,
),)
_environment = run.base.environment


def environment():
    value = _environment()
    value['EMBER_EP_EAGER_PREFILL'] = '1'
    return value


run.base.environment = environment

if __name__ == '__main__':
    run.main()
