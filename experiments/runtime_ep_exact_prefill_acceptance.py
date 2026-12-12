"""Full-model SAVE/LOAD for the BF16-equivalent prefill and fused decode path."""
from pathlib import Path

import runtime_ep_cute_cache_acceptance as run


run.OUT = Path('/home/kanascale/Ember/experiments/runs/ep-exact-prefill-qwen3-30b-a3b-20261211')
run.ARCHIVE = run.OUT / 'archive-ep4-exact-prefill'
run.PORT = 32449
run.SOURCE_PATHS += ('ember/models/dense.py',)

_environment = run.environment


def environment():
    value = _environment()
    value.pop('CUTE_DSL_CACHE_DIR', None)
    return value


run.environment = environment

if __name__ == '__main__':
    run.main()
