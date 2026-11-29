import json,os,runpy,subprocess,sys
from pathlib import Path
repo=Path('/home/kanascale/Ember')
root=repo/'experiments/runs/tp4-direct-template-2026-11-29a'
sys.path.insert(0,str(repo/'experiments'))
from run_sglang_custom_ar_screen import wait_gpus_empty
claim=sys.argv[1]
summary=json.loads((root/'model-summary.json').read_text())
assert len(summary['arms'])==9
assert not (root/'performance-3-baseline').exists()
(root/'model-summary-before-final-arm.json').write_text(json.dumps(summary,indent=2))
os.environ['PYTHONPATH']='/home/kanascale/ember-baselines/overlays/sglang-direct-baseline:/home/kanascale/Ember'
os.environ['EMBER_FOUNDRY_BINARY_AUDIT']='1'
try:
    sys.argv=[str(repo/'experiments/run_sglang_foundry_tp2.py'),'--claim-id',claim,'--gpus','0','1','2','3','--model','/home/kanascale/models/Qwen3-32B','--output',str(root/'performance-3-baseline'),'--sglang-commit','b8eab207d843333be3a5a6739678dd59fe47e89a','--modes','load','--existing-config',str(root/'baseline.toml'),'--tp4-pull-restore','--concurrency','1','32','64','--source-manifest',str(root/'baseline-source.json'),'--single-load-budget','180','--runs','3']
    runpy.run_path(sys.argv[0],run_name='__main__')
    result=json.loads((root/'performance-3-baseline/summary.json').read_text())
    assert result['all_passed']
    summary['arms'].append(dict(key='performance-3-baseline',phase='performance',mode='baseline',model=result['arms'][0],direct_views=0))
    summary['all_passed']=True
    summary['final_arm_claim_id']=claim
    summary['final_arm_note']='Initial 300-second workload budget plus 120-second cleanup gate stopped before this arm. Completed once with an enforced 180-second workload deadline plus 120-second cleanup margin; model command unchanged.'
    (root/'model-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
finally:
    wait_gpus_empty(['0','1','2','3'])
    released=json.loads(subprocess.check_output(['scheduler','claim','release',claim],text=True))
    (root/'final-arm-claim-release.json').write_text(json.dumps(released,indent=2)+'\n')
