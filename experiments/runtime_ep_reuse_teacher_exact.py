import sys,os,json
from pathlib import Path
import runtime_ep_three_framework_comparison as measure
ROOT=Path('/home/kanascale/Ember')
OUT=ROOT/'experiments/runs/ep-tp-reuse-20261211'
if sys.argv[1:]!=['child']:
    measure.GPUS=('0','1','2','3');measure.LEASE='r_5c67800633b14b2aacd8f1140f173c4b'
    measure.allocation()
    env=measure.environment('ember');env['EMBER_EP_EAGER_PREFILL']='0'
    os.execve(measure.PYTHON,[measure.PYTHON,__file__,'child'],env)
import torch
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
reference=json.loads((ROOT/'experiments/runs/ep-real-qwen3-30b-a3b-20261211/hf_reference.json').read_text())
context=reference['prompt_ids']+reference['generated_ids'][:13]
values={}
for label,archive,enabled in [

 ('candidate',OUT/'archive-tp-reuse-exact','1')]:
    os.environ['EMBER_EP_EXECUTION_FUSION']=enabled
    config=ParallelConfig(model=str(measure.MODEL),world_size=4,attention_tp_size=1,mode='load',
        archive=str(archive),max_batch=4,max_context=4096,block_size=16,num_blocks=1025,
        prefill_chunk_size=128,dtype='bfloat16',attention='flashinfer',timeout=1200,
        overlap_weight_loading=True,ep_fused_moe=True,ep_attention_dp=True,ep_decode_relay=True)
    engine=DistributedEngine(config,log_dir=OUT/('teacher-exact-'+label))
    try:
        replies=engine.teacher_logits(context,prefill_chunk_size=128)
        values[label]=torch.tensor(replies[0]['logits'])
    finally:engine.close()
previous=torch.load(OUT/'teacher-tensors.pt',weights_only=True)
hf=previous['hf']
values['baseline']=previous['baseline']
def compare(x):
    d=x-hf
    return dict(relative_rmse=float(d.square().mean().sqrt()/hf.square().mean().sqrt()),
        max_abs=float(d.abs().max()),top1=int(x.argmax()),hf_top1=int(hf.argmax()))
result={name:compare(x) for name,x in values.items()}
torch.save(dict(**values,hf=hf,context=context),OUT/'teacher-exact-tensors.pt')
(OUT/'teacher-exact-reference.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
