"""Sequential old LOAD, new SAVE, new LOAD in the authoritative workspace."""
from pathlib import Path
import json, sys, subprocess
import runtime_ep_three_framework_comparison as measure
import runtime_ep_fused_acceptance as prepare
ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-router-model-20261211'
OLD = ROOT / 'experiments/runs/ep-decode-tactic-20261211/archive-tile64'
NEW = OUT / 'archive-router-exact'

def main(stage):
    OUT.mkdir(exist_ok=True)
    measure.LEASE = 'c_79e1da0075754f58881ca94f9a8621b2'
    measure.ARCHIVE = OLD if stage == 'baseline' else NEW
    original = measure.command
    measure.command = lambda arm, output: original(arm, output) + ['--ep-attention-dp', '--ep-decode-relay']
    environment = measure.environment
    def env(arm):
        value = environment(arm)
        value['EMBER_EP_EAGER_PREFILL'] = '0'
        return value
    measure.environment = env
    prepare.SOURCE_PATHS += ('ember/models/moe_route.py',)
    identity = prepare.identity()
    measure.write(OUT / (stage+'-exact-identity-before.json'), identity)
    (OUT / (stage+'-exact-dirty.patch')).write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
    if stage == 'save':
        prepare.OUT, prepare.ARCHIVE = OUT/'exact', NEW
        original_save = prepare.command
        prepare.command = lambda mode, logs: original_save(mode, logs) + ['--ep-attention-dp', '--ep-decode-relay']
        prepare.environment = lambda: env('ember')
        prepare.OUT.mkdir(exist_ok=True)
        prepare.run('save')
    else:
        measure.run_arm('ember', OUT / (stage+'-exact'))
    after = prepare.identity()
    measure.write(OUT / (stage+'-exact-identity-after.json'), after)
    assert identity == after
    if stage == 'candidate':
        base=json.loads((OUT/'baseline/summary.json').read_text())
        candidate=json.loads((OUT/'candidate-exact/summary.json').read_text())
        saved=json.loads((OUT/'exact/save/summary.json').read_text())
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
