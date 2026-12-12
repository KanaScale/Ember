"""One fixed-shape router numerical and graph-time comparison."""
import json, os, subprocess
from datetime import datetime
from pathlib import Path
r=Path('/home/kanascale/Ember');out=r/'experiments/runs/ep-finalize-20261211';out.mkdir(exist_ok=True)
s=json.loads(subprocess.check_output(['scheduler','status','--gpus','4']))
now=datetime.fromisoformat(s['now']);assert any(a['state']=='active' and '4' in a['active_gpu_ids'] and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end']) for a in s['my_allocations'])
assert s['monitor']['fresh'] and not s['monitor']['processes']['4']
os.environ['CUDA_VISIBLE_DEVICES']='4'
import torch
import torch.nn.functional as F
from safetensors import safe_open
m=Path('/home/kanascale/models/Qwen3-30B-A3B');index=json.loads((m/'model.safetensors.index.json').read_text())['weight_map'];name='model.layers.0.mlp.gate.weight'
with safe_open(m/index[name],framework='pt',device='cpu') as f:gate=f.get_tensor(name).cuda()
x=torch.load(r/'experiments/runs/ep-stable-decode-diagnosis-20261211/fixture.pt',map_location='cpu',weights_only=True)['x'].cuda()
z=F.linear(x,gate)
def old():
 from ember.models.moe_route import route_top8 as current
 return current(torch.softmax(z.float(),-1))
def new():
 scores,ids=z.topk(8,dim=-1)
 return torch.softmax(scores.float(),-1),ids.int()
from ep_route_normalized_candidate import route_top8
def fused():return route_top8(torch.softmax(z.float(),-1))
result={};outputs=[]
for name,fn in [('old',old),('fused',fused)]:
 for _ in range(3):fn()
 torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):y=fn()
 for _ in range(3):g.replay()
 torch.cuda.synchronize();a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 a.record()
 for _ in range(100):g.replay()
 b.record();b.synchronize();result[name]=a.elapsed_time(b)/100;outputs.append([t.cpu() for t in y])
result['ids_equal']=torch.equal(outputs[0][1],outputs[1][1]);result['scores_max_abs']=(outputs[0][0]-outputs[1][0]).abs().max().item()
(out/'route-normalized-warp1-probe.json').write_text(json.dumps(result,indent=2));print(result)

torch.manual_seed(31)
z=torch.cat([z,torch.randn(4096,128,device='cuda',dtype=torch.bfloat16),torch.zeros(4,128,device='cuda',dtype=torch.bfloat16),torch.randint(-2,3,(32,128),device='cuda').bfloat16()])
a,ai=old();b,bi=fused()
check={'rows':len(z),'ids_equal':torch.equal(ai,bi),'mismatched_ids':int((ai!=bi).sum()),'max_score_error':float((a-b).abs().max())}
(out/'route-normalized-warp1-correctness.json').write_text(json.dumps(check,indent=2));print(check)
assert check['ids_equal'] and check['max_score_error'] == 0
