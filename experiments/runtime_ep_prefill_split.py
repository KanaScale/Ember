"""One fused-decode, eager-local-prefill EP LOAD diagnostic."""
from pathlib import Path
from datetime import datetime
import json
import subprocess

import runtime_ep_long_output as run


run.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-prefill-split-20261211')
run.GROUPS = (run.GROUPS[1],)
def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4', '5', '6', '7']))
    now = datetime.fromisoformat(state['now'])
    leases = [x for x in state['my_allocations'] if x['state'] == 'active'
              and set(('4', '5', '6', '7')) <= set(x['active_gpu_ids'])
              and datetime.fromisoformat(x['start']) <= now
              and (datetime.fromisoformat(x['end']) - now).total_seconds() > 120]
    if not leases or not state['monitor']['fresh'] or any(state['monitor']['processes'][gpu]
                                                           for gpu in ('4', '5', '6', '7')):
        raise RuntimeError('GPU4-7 unavailable')
    return leases[0]['id'], state['now']

run.base.allocation = allocation
run.main()
