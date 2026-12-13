"""One GPU: cached SIMT plans versus normal planning across page boundaries."""
import os,sys,json,subprocess
from pathlib import Path
from datetime import datetime
ROOT=Path('/home/kanascale/Ember')
OUT=ROOT/'experiments/runs/ep-plan-reuse-20261211'
state=json.loads(subprocess.check_output(['scheduler','status','--gpus','0']))
lease=next(a for a in state['my_allocations'] if a['id']=='r_96515aca851b4ca593a89c78234d0d38')
now=datetime.fromisoformat(state['now'])
assert lease['state']=='active' and datetime.fromisoformat(lease['start'])<=now<datetime.fromisoformat(lease['end'])
assert state['monitor']['fresh'] and not state['monitor']['processes']['0']
os.environ['CUDA_VISIBLE_DEVICES']='0'
sys.path.insert(0,str(ROOT))
import torch
from types import SimpleNamespace
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
from ember.execution.execution_plan import DecodeExecutionPlan,GraphEntry
from ember.resources.workspace_plan import qualified_backend_files
assert qualified_backend_files()
torch.set_num_threads(1);torch.manual_seed(19)
q=torch.randn(1,32,128,device='cuda',dtype=torch.bfloat16)
kv=tuple(torch.randn(256,16,4,128,device='cuda',dtype=q.dtype) for _ in range(2))
m=object.__new__(DecodeExecutionPlan)
m.cache=SimpleNamespace(geometry=SimpleNamespace(kv_heads=4,head_dim=128,block_size=16),key=kv[0])
m.model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=32))
m.profile=m.tensor_core_decode=False;m.step_resources=None;m.plan_reuses=0
entries=[]
for cached in (False,True):
 indptr=torch.zeros(2,device='cuda',dtype=torch.int32)
 indices=torch.zeros(256,device='cuda',dtype=torch.int32)
 last=torch.ones(1,device='cuda',dtype=torch.int32)
 wrapper=BatchDecodeWithPagedKVCacheWrapper(torch.empty(128*1024*1024,device='cuda',dtype=torch.uint8),
     kv_layout='NHD',use_cuda_graph=True,use_tensor_cores=False,
     paged_kv_indptr_buffer=indptr,paged_kv_indices_buffer=indices,paged_kv_last_page_len_buffer=last)
 host=torch.empty(1,dtype=torch.int32,pin_memory=True) if cached else None
 e=GraphEntry(1,None,None,None,None,None,last_page_len=last,decode_attention=wrapper,
              last_page_host=host,last_page_array=host.numpy() if cached else None)
 m._plan_attention(e,[0,1],[0],[1])
 for _ in range(2):wrapper.run(q,kv)
 torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):y=wrapper.run(q,kv)
 entries.append((e,g,y))
records=[]
cases=[(n,list(range((n+15)//16))) for n in (1,2,15,16,17,18,31,32,33,34,47,48,49,50,63,64,1023,1024,1025,2047,2048,2049,4095,4096)]
cases += [(64,[7,5,3,1]),(63,[7,5,3,1]),(1,[0]),(2,[0])]
for n,pages in cases:
 for e,g,y in entries:
  m._plan_attention(e,[0,len(pages)],pages,[(n-1)%16+1]);g.replay()
 torch.cuda.synchronize()
 equal=torch.equal(entries[0][2],entries[1][2])
 records.append(dict(length=n,pages=pages,equal=equal,max_abs=float((entries[0][2]-entries[1][2]).abs().max())))
 assert equal,records[-1]
(OUT/'gpu-numerics-full-context.json').write_text(json.dumps(dict(passed=True,plan_reuses=m.plan_reuses,cases=records),indent=2))
print('PASS',len(records),'cases;',m.plan_reuses,'plan reuses')
