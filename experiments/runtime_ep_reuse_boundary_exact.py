import os,json,subprocess
from datetime import datetime
from pathlib import Path
s=json.loads(subprocess.check_output(['scheduler','status','--gpus','0']))
a=next(a for a in s['my_allocations'] if a['id']=='r_5c67800633b14b2aacd8f1140f173c4b')
assert a['state']=='active' and datetime.fromisoformat(a['start'])<=datetime.fromisoformat(s['now'])<datetime.fromisoformat(a['end'])
assert s['monitor']['fresh'] and not s['monitor']['processes']['0']
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch
from ember.models.prepared_norm import PreparedNorm
from ember.models.prefill_prepare import prepare_prefill
from flashinfer.rope import apply_rope_pos_ids
torch.manual_seed(91)
norm=PreparedNorm('cuda'); result={}
def diff(a,b):
 d=a.float()-b.float()
 return dict(equal=torch.equal(a,b),max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()),relative_rmse=float(d.square().mean().sqrt()/b.float().square().mean().sqrt()))
x=torch.randn(4,2048,device='cuda',dtype=torch.bfloat16)
res=torch.randn_like(x);w=torch.randn(2048,device='cuda',dtype=torch.bfloat16)
old=norm.rmsnorm(x+res,w,1e-6)
from ember.models.residual_norm import add_rmsnorm_bf16_residual
new=x.clone();rr=res.clone();add_rmsnorm_bf16_residual(new,rr,w,1e-6)
fp=x.float()+res.float()
reference=fp*torch.rsqrt(fp.square().mean(-1,keepdim=True)+1e-6)*w.float()
result['norm_old_new']=diff(new,old);result['norm_new_fp32']=diff(new,reference);result['norm_old_fp32']=diff(old,reference)
HQ,HK,D=32,4,128
qkv=torch.randn(4,(HQ+2*HK)*D,device='cuda',dtype=torch.bfloat16)
qw=torch.randn(D,device='cuda',dtype=torch.bfloat16);kw=torch.randn_like(qw)
pos=torch.tensor([0,13,71,127],device='cuda');slots=torch.arange(4,device='cuda')
q,k,v=qkv.split([HQ*D,HK*D,HK*D],-1)
q=norm.rmsnorm(q.reshape(-1,D),qw,1e-6).reshape(4,HQ,D)
k=norm.rmsnorm(k.reshape(-1,D),kw,1e-6).reshape(4,HK,D)
q,k=apply_rope_pos_ids(q,k,pos,interleave=False,rope_theta=1000000.)
key=torch.empty(4,HK,D,device='cuda',dtype=torch.bfloat16);val=torch.empty_like(key)
out=prepare_prefill(qkv,qw,kw,pos,slots,key,val,HQ,HK,D,1e-6,1000000.)
result['q']=diff(out,q);result['k']=diff(key,k);result['v']=diff(val,v.reshape_as(val))
p=Path('/home/kanascale/Ember/experiments/runs/ep-tp-reuse-20261211')
(p/'boundary-exact.json').write_text(json.dumps(result,indent=2));print(result)
