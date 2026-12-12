import os,json,subprocess
from datetime import datetime
from pathlib import Path
s=json.loads(subprocess.check_output(['scheduler','status','--gpus','0']))
a=next(a for a in s['my_allocations'] if a['id']=='r_5c67800633b14b2aacd8f1140f173c4b')
assert datetime.fromisoformat(a['start'])<=datetime.fromisoformat(s['now'])<datetime.fromisoformat(a['end'])
assert s['monitor']['fresh'] and not s['monitor']['processes']['0']
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,triton
from ember.models.residual_norm import _add_rmsnorm
from ember.models.prepared_norm import PreparedNorm
out=Path('/home/kanascale/Ember/experiments/runs/ep-tp-reuse-fix-20261211')
data=torch.load(out/'operators-fixed/first-add.pt',weights_only=True)
x=data['x'][:1].cuda();r=data['r'][:1].cuda();w=data['w'].cuda()
norm=PreparedNorm('cuda');expected=norm.rmsnorm(x+r,w,data['eps'])
results={}
for warps in [4,1,2]:
 a=x.clone();b=r.clone()
 def run():_add_rmsnorm[(1,)](a,b,w,2048,data['eps'],2048,ROUND_STORAGE=True,num_warps=warps,enable_fp_fusion=False)
 run();assert torch.equal(a,expected)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  for _ in range(100):run()
 start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
 start.record();graph.replay();end.record();end.synchronize()
 results[str(warps)]=start.elapsed_time(end)*10
print(results);(out/'norm-latency.json').write_text(json.dumps(results,indent=2))
