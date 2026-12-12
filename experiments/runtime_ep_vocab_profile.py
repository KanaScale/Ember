from pathlib import Path
import json
import runtime_ep_three_framework_comparison as measure
import runtime_ep_fused_acceptance as prepare
ROOT=Path('/home/kanascale/Ember')
OUT=ROOT/'experiments/runs/ep-vocab-profile-20261211'
measure.GPUS=('0','1','2','3');measure.LEASE='r_96515aca851b4ca593a89c78234d0d38'
measure.ARCHIVE=ROOT/'experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2'
old=measure.command
measure.command=lambda arm,output:old(arm,output)+['--ep-attention-dp','--ep-decode-relay']
oldenv=measure.environment
def env(arm):
 e=oldenv(arm);e['EMBER_EP_VOCAB_SHARD']='1';e['EMBER_EP_INPUT_STAGING']='1';e['EMBER_EP_PLAN_REUSE']='1';e['EMBER_EP_SMALL_EXPERTS']='1';e['EMBER_EP_EXECUTION_FUSION']='1';e['EMBER_EP_EAGER_PREFILL']='0';return e
measure.environment=env
prepare.SOURCE_PATHS += ('ember/models/small_moe.py','ember/models/moe_route.py')
before=prepare.identity();measure.write(OUT/'profile-identity-before.json',before)
measure.run_arm('ember',OUT/'profile')
after=prepare.identity();measure.write(OUT/'profile-identity-after.json',after);assert before==after
