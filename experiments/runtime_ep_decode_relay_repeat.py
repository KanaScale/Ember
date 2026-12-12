"""Repeat the same EP relay A/B after reverting the collective borrow candidate."""
from pathlib import Path
from datetime import datetime
import json
import subprocess
import runtime_ep_decode_relay_ab as experiment

experiment.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-decode-relay-repeat-20261211')


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4', '5', '6', '7']))
    now = datetime.fromisoformat(state['now'])
    lease = next(x for x in state['my_allocations'] if x['id'] == experiment.measure.LEASE)
    assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == {'4', '5', '6', '7'}
    assert (datetime.fromisoformat(lease['end']) - now).total_seconds() > 180
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not any(state['monitor']['processes'][g] for g in ('4', '5', '6', '7'))
    return state['now']


experiment.measure.allocation = allocation

if __name__ == '__main__':
    experiment.main()
