"""Same real LM-head weights and four inputs; full versus TP vocabulary slices."""
import os,sys,json,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path('/home/kanascale/Ember');OUT=ROOT/'experiments/runs/ep-vocab-shard-20261211'
state=json.loads(subprocess.check_output(['scheduler','status','--gpus','0']))
lease=next(x for x in state['my_allocations'] if x['id']=='r_96515aca851b4ca593a89c78234d0d38')
now=datetime.fromisoformat(state['now'])
assert lease['state']=='active' and datetime.fromisoformat(lease['start'])<=now<datetime.fromisoformat(lease['end'])
assert state['monitor']['fresh'] and not state['monitor']['processes']['0']
os.environ['CUDA_VISIBLE_DEVICES']='0';sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from safetensors import safe_open
from ember.execution.greedy_output import local_candidate,select_candidates
from ember.models.tp_fastpath import vocab_partition_width
torch.set_num_threads(1);torch.manual_seed(23)
model=Path('/home/kanascale/models/Qwen3-30B-A3B')
index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
with safe_open(model/index['lm_head.weight'],framework='pt',device='cpu') as f:w=f.get_tensor('lm_head.weight').cuda()
x=torch.randn(4,w.shape[1],device='cuda',dtype=w.dtype)
width=vocab_partition_width(w.shape[0],4)
def measure(fn):
 for _ in range(3):fn()
 torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):y=fn()
 for _ in range(3):g.replay()
 a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 a.record()
 for _ in range(100):g.replay()
 b.record();b.synchronize()
 return a.elapsed_time(b)*10
reference=torch.cat([F.linear(x[i:i+1],w) for i in range(4)])
base=measure(lambda:F.linear(x[:1],w).argmax(-1))
rows=[];candidates=[]
for rank in range(4):
 part=w[rank*width:(rank+1)*width]
 y=F.linear(x,part);expected=reference[:,rank*width:(rank+1)*width]
 c=local_candidate(y,rank*width,w.shape[0]);candidates.append(c)
 us=measure(lambda:local_candidate(F.linear(x,part),rank*width,w.shape[0]))
 rows.append(dict(rank=rank,local_projection_and_candidate_us=us,logits_equal=torch.equal(y,expected),max_abs=float((y-expected).abs().max())))
actual=select_candidates(torch.stack(candidates))
equal=torch.equal(reference.argmax(-1),actual)
# Zero hidden exercises an all-vocabulary tie, including across shard boundaries.
ties=torch.stack([local_candidate(F.linear(torch.zeros_like(x),w[i*width:(i+1)*width]),i*width,w.shape[0]) for i in range(4)])
assert torch.equal(select_candidates(ties),torch.zeros(4,device='cuda',dtype=torch.long))
result=dict(full_projection_and_argmax_us=base,shards=rows,greedy_equal=equal,full_tokens=reference.argmax(-1).tolist(),sharded_tokens=actual.tolist(),tie_passed=True)
(OUT/'head-probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
assert equal
