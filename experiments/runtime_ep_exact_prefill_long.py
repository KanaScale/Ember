"""Four concurrent 128-token requests for the packed-prefill candidate."""
from pathlib import Path

import runtime_ep_long_output as run

run.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-exact-prefill-long-20261211')
run.GROUPS = ((
    'candidate',
    Path('/home/kanascale/Ember/experiments/runs/ep-exact-prefill-qwen3-30b-a3b-20261211/archive-ep4-exact-prefill'),
    True,
),)

if __name__ == '__main__':
    run.main()
