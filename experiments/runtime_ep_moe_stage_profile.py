"""Same real input, same expert GEMMs, only fixed-order finalize changes."""
import json, os, subprocess
from pathlib import Path
from datetime import datetime
ROOT=Path('/home/kanascale/Ember')
OUT=ROOT/'experiments/runs/ep-finalize-20261211'
OUT.mkdir(exist_ok=True)
s=json.loads(subprocess.check_output(['scheduler','status','--gpus','4']))
lease=next(a for a in s['my_allocations'] if a['id']=='c_74cdd88e9af2457092fd657d3b57fbf2')
now=datetime.fromisoformat(s['now'])
assert lease['state']=='active' and '4' in lease['active_gpu_ids'] and datetime.fromisoformat(lease['start'])<=now<datetime.fromisoformat(lease['end'])
assert s['monitor']['fresh'] and not s['monitor']['processes']['4']
os.environ['CUDA_VISIBLE_DEVICES']='4'
import torch
from safetensors import safe_open
from flashinfer import cute_dsl_fused_moe_bf16
from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import interleave_up_gate_sm90

from flashinfer.fused_moe.cute_dsl.moe_utils import moe_unpermute
torch.set_num_threads(1)
f=torch.load(ROOT/'experiments/runs/ep-stable-decode-diagnosis-20261211/fixture.pt',weights_only=True)
x,ids,scores=[f[k].cuda() for k in ('x','ids','scores')]
MODEL=Path('/home/kanascale/models/Qwen3-30B-A3B')
index=json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
tactic=(64,((64,64),1),((64,64),(1,1),False))
def measure(fn):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):y=fn()
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(100):graph.replay()
    b.record();b.synchronize()
    return a.elapsed_time(b)*10,y.clone()
rows=[]
for rank in range(1):
    parts={k:[] for k in ('gate','up','down')}
    for expert in range(rank*32,(rank+1)*32):
        for kind in parts:
            name=f'model.layers.0.mlp.experts.{expert}.{kind}_proj.weight'
            with safe_open(MODEL/index[name],framework='pt',device='cpu') as f:
                parts[kind].append(f.get_tensor(name))
    w1=interleave_up_gate_sm90(torch.cat((torch.stack(parts['gate']),torch.stack(parts['up'])),1).cuda())
    w2=torch.stack(parts['down']).cuda()
    old=lambda:cute_dsl_fused_moe_bf16(x,ids,scores,w1,w2,num_experts=128,top_k=8,num_local_experts=32,local_expert_offset=rank*32,use_fused_finalize=False,tactic=tactic)
    new=lambda:cute_dsl_fused_moe_bf16(x,ids,scores,w1,w2,num_experts=128,top_k=8,num_local_experts=32,local_expert_offset=rank*32,use_fused_finalize=False,tactic=(64,((64,64),1),((64,128),(1,1),False)))
    for _ in range(3):old()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):actual=old()
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(10):graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
