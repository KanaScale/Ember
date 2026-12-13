"""Withdrawn planner experiment: run inside decode-gap-20261208/candidate-planner.

The production PreparedDecodePlanner was reverted after the LOAD comparison.
"""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def main():
    output=Path(sys.argv[1])
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now=datetime.fromisoformat(state['now'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not any(state['monitor']['processes'].values())
    assert any(a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'} and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end']) for a in state['my_allocations'])
    import torch
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from ember.resources.workspace_plan import bind_decode_int_workspace, PreparedDecodePlanner
    torch.manual_seed(19)
    rows=[]
    for batch in (1,16):
        capacity=4096;pages=capacity//16
        key=torch.randn(batch*pages,16,2,128,device='cuda',dtype=torch.bfloat16)
        value=torch.randn_like(key);query=torch.randn(batch,16,128,device='cuda',dtype=torch.bfloat16)
        wrappers=[]
        for tc in (False,True):
            wrapper=BatchDecodeWithPagedKVCacheWrapper(torch.zeros(128*1024*1024,device='cuda',dtype=torch.uint8),
                kv_layout='NHD',use_cuda_graph=True,use_tensor_cores=tc,backend='fa2' if tc else 'auto',
                paged_kv_indptr_buffer=torch.zeros(batch+1,device='cuda',dtype=torch.int32),
                paged_kv_indices_buffer=torch.zeros(batch*pages,device='cuda',dtype=torch.int32),
                paged_kv_last_page_len_buffer=torch.ones(batch,device='cuda',dtype=torch.int32))
            bind_decode_int_workspace(wrapper,batch=batch,max_context=capacity,num_qo_heads=16,
                num_kv_heads=2,head_dim=128,page_size=16,dtype=torch.bfloat16,disable_split_kv=not tc)
            wrappers.append(wrapper)
        bound = None
        def plan(lengths):
            counts=[(n+15)//16 for n in lengths];indptr=[0];indices=[]
            for i,n in enumerate(counts):indices.extend(range(i*pages,i*pages+n));indptr.append(len(indices))
            args=[torch.tensor(v,dtype=torch.int32) for v in (indptr,indices,[(n-1)%16+1 for n in lengths])]
            for w in wrappers:w.plan(*args,num_qo_heads=16,num_kv_heads=2,head_dim=128,page_size=16,
                                    q_data_type=torch.bfloat16,kv_data_type=torch.bfloat16,disable_split_kv=not w.use_tensor_cores)
        plan([1]*batch)
        bound = PreparedDecodePlanner(wrappers[1],batch=batch,num_qo_heads=16,num_kv_heads=2,head_dim=128,page_size=16)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):wrappers[1].run(query,(key,value))
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):captured=wrappers[1].run(query,(key,value))
        captured_plan=list(wrappers[1]._plan_info)
        for length in (160 if batch==1 else 2064,4096,17,1):
            lengths=[max(1,length-i%3) for i in range(batch)]
            plan(lengths)
            eager=wrappers[1].run(query,(key,value));reference=wrappers[0].run(query,(key,value))
            counts=[(n+15)//16 for n in lengths];indptr=[0];indices=[]
            for i,n in enumerate(counts):indices.extend(range(i*pages,i*pages+n));indptr.append(len(indices))
            args=[torch.tensor(v,dtype=torch.int32) for v in (indptr,indices,[(n-1)%16+1 for n in lengths])]
            bound(*args)
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(captured,eager,rtol=0,atol=0)
            torch.testing.assert_close(captured,reference,rtol=.02,atol=.01)
            assert list(wrappers[1]._plan_info)==captured_plan
            rows.append(dict(batch=batch,lengths=lengths,int_bytes=wrappers[1]._int_workspace_buffer.numel(),
                             plan_info=captured_plan,max_abs_difference=(captured.float()-reference.float()).abs().max().item()))
        graph.reset()
    output.write_text(json.dumps(dict(passed=True,allocation=state,checks=rows),indent=2))
    print(json.dumps(dict(passed=True,checks=len(rows))))


if __name__=='__main__':main()
