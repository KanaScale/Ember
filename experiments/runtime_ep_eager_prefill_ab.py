"""LOAD the same fused EP archive with full and eager prefill modes."""
from pathlib import Path
import sys

import runtime_ep_cute_cache_acceptance as run


ROOT = Path('/home/kanascale/Ember')
run.ARCHIVE = ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused'
run.SOURCE_PATHS += ('ember/models/dense.py',)
_environment = run.environment


for label, enabled, port in (('full-fused', False, 32450), ('eager-prefill', True, 32451)):
    run.OUT = ROOT / 'experiments/runs/ep-eager-prefill-ab-20261211' / label
    run.PORT = port
    def environment():
        value = _environment()
        value.pop('CUTE_DSL_CACHE_DIR', None)
        if enabled:
            value['EMBER_EP_EAGER_PREFILL'] = '1'
        return value
    run.environment = environment
    sys.argv = [__file__, 'load']
    run.main()
