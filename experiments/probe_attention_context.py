"""Compare FA2/FA3 for the existing 192-row two-request graph shape."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess


def main():
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now=datetime.fromisoformat(state['now'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not any(state['monitor']['processes'].values())
    assert any(a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'}
               and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end'])
               for a in state['my_allocations'])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4'
    import torch
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
    torch.manual_seed(713)
    # Match the VMM token stride: [token, K/V, layer, KV head, head dim].
    backing=torch.randn(4096,2,64,2,128,device='cuda',dtype=torch.bfloat16)
    key,value=(backing[:,i,0].view(256,16,2,128) for i in (0,1))
    query=torch.randn(192,16,128,device='cuda',dtype=torch.bfloat16)
    stream=torch.cuda.Stream();results=[]
    for context in (128,512,1024,1536,2048):
        reference=None
        for backend in ('fa3','fa2'):
            ws=torch.empty(128*1024*1024,device='cuda',dtype=torch.uint8)
            wrapper=BatchPrefillWithPagedKVCacheWrapper(ws,kv_layout='NHD',backend=backend,
                use_cuda_graph=True,max_total_num_rows=192,
                qo_indptr_buf=torch.empty(3,dtype=torch.int32,device='cuda'),
                paged_kv_indptr_buf=torch.empty(3,dtype=torch.int32,device='cuda'),
                paged_kv_indices_buf=torch.empty(256,dtype=torch.int32,device='cuda'),
                paged_kv_last_page_len_buf=torch.empty(2,dtype=torch.int32,device='cuda'))
            wrapper.plan(torch.tensor([0,128,192],dtype=torch.int32),torch.tensor([0,context//16,2*context//16],dtype=torch.int32),
                         torch.arange(2*context//16,dtype=torch.int32),torch.tensor([16,16],dtype=torch.int32),
                         num_qo_heads=16,num_kv_heads=2,head_dim_qk=128,page_size=16,
                         causal=True,q_data_type=torch.bfloat16,kv_data_type=torch.bfloat16)
            out=torch.empty_like(query);torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                for _ in range(3):wrapper.run(query,(key,value),out=out)
            stream.synchronize()
            if reference is None:reference=out.clone()
            delta=out.float()-reference.float()
            l2=float(delta.norm()/reference.float().norm());assert l2<0.01,l2
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(16):wrapper.run(query,(key,value),out=out)
            graph.replay();torch.cuda.synchronize()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();graph.replay();b.record();b.synchronize()
            results.append({'context':context,'backend':backend,'us':a.elapsed_time(b)*1000/16,
                            'relative_l2':l2,'max_abs':float(delta.abs().max()),'plan':list(wrapper._plan_info)})
    Path('attention-context-probe.json').write_text(json.dumps({'results':results,'allocation':state['my_allocations']},indent=2))
    print(json.dumps(results))


if __name__=='__main__':main()
