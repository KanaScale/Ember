"""Sequential old LOAD, new SAVE, new LOAD in the authoritative workspace."""
from pathlib import Path
import json, sys, subprocess
import runtime_ep_three_framework_comparison as measure
import runtime_ep_fused_acceptance as prepare
ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-vocab-control-20261211'
OLD = ROOT / 'experiments/runs/ep-input-staging-20261211/archive-input-staging'
NEW = ROOT / 'experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2'

def main(stage):
    if stage not in ('baseline','candidate'):
        raise ValueError('controlled admission compares existing LOAD archives only')
    # Each LOAD takes about 30s including cleanup; retain a 180s allocation margin.
    def allocated(empty=True):
        from datetime import datetime
        state=json.loads(subprocess.check_output(['scheduler','status','--gpus',*measure.GPUS]))
        now=datetime.fromisoformat(state['now'])
        lease=next(x for x in state['my_allocations'] if x['id']==measure.LEASE)
        assert lease['state']=='active' and set(lease['active_gpu_ids'])==set(measure.GPUS)
        assert datetime.fromisoformat(lease['start'])<=now
        assert (datetime.fromisoformat(lease['end'])-now).total_seconds()>180
        assert state['monitor']['fresh'] and not state['monitor']['error']
        if empty:assert not any(state['monitor']['processes'][g] for g in measure.GPUS)
        return state['now']
    measure.allocation=allocated
    OUT.mkdir(exist_ok=True)
    measure.LEASE = 'r_96515aca851b4ca593a89c78234d0d38'
    measure.GPUS = prepare.GPU_IDS = ('0', '1', '2', '3')
    measure.ARCHIVE = OLD if stage == 'baseline' else NEW
    original = measure.command
    measure.command = lambda arm, output: original(arm, output) + ['--ep-attention-dp', '--ep-decode-relay', '--admission-window-ms', '5']
    environment = measure.environment
    def env(arm):
        value = environment(arm)
        value['EMBER_EP_EAGER_PREFILL'] = '0'
        value['EMBER_EP_SMALL_EXPERTS'] = '1'
        value['EMBER_EP_EXECUTION_FUSION'] = '1'
        value['EMBER_EP_INPUT_STAGING'] = '1'
        value['EMBER_EP_PLAN_REUSE'] = '1'
        value['EMBER_EP_VOCAB_SHARD'] = '0' if stage == 'baseline' else '1'
        return value
    measure.environment = env
    prepare.SOURCE_PATHS += ('ember/models/moe_route.py','ember/models/tp_fastpath.py','ember/models/dense.py','ember/models/prefill_prepare.py','ember/models/residual_norm.py','ember/models/small_moe.py')
    identity = prepare.identity()
    measure.write(OUT / (stage+'-exact-identity-before.json'), identity)
    (OUT / (stage+'-exact-dirty.patch')).write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
    if stage == 'save':
        prepare.OUT, prepare.ARCHIVE = OUT/'exact-v2', NEW
        prepare.OUT.mkdir(exist_ok=True)
        original_save = prepare.command
        prepare.command = lambda mode, logs: original_save(mode, logs) + ['--ep-attention-dp', '--ep-decode-relay', '--admission-window-ms', '5']
        prepare.environment = lambda: env('ember')
        prepare.run('save')
    else:
        measure.run_arm('ember', OUT / (stage+'-exact'))
    after = prepare.identity()
    measure.write(OUT / (stage+'-exact-identity-after.json'), after)
    assert identity == after
    if stage == 'candidate':
        base=json.loads((OUT/'baseline-exact/summary.json').read_text())
        candidate=json.loads((OUT/'candidate-exact/summary.json').read_text())
        saved=json.loads((ROOT/'experiments/runs/ep-vocab-shard-20261211/exact-v2/save/summary.json').read_text())
        equal=(base['first_16']['output']==candidate['first_16']['output'] and
          [x['output'] for x in base['four_128']['requests']]==[x['output'] for x in candidate['four_128']['requests']])
        assert candidate['first_16']['output'][:4] == saved['first']['answer']['token_ids']
        result={'outputs_equal':equal,'baseline':base,'candidate':candidate,'save':saved,
                'archive_sha256':measure.digest(NEW/'complete.json')}
        measure.write(OUT/'comparison-exact.json',result)
        print(json.dumps({'outputs_equal':equal,'baseline_tps':base['four_128']['tokens_per_second'],
                         'candidate_tps':candidate['four_128']['tokens_per_second']}),flush=True)
        assert equal
if __name__ == '__main__': main(sys.argv[1])
