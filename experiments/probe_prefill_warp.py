"""Compare four-warp and one-warp preparation, including native graph execution."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess


def main():
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now=datetime.fromisoformat(state['now'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert any(a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'}
               and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end'])
               for a in state['my_allocations'])
    assert not any(state['monitor']['processes'].values())
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4'
    import torch
    from ember.models.prefill_prepare import prepare_prefill
    import importlib.util
    spec=importlib.util.spec_from_file_location("baseline_prepare",Path("baseline/ember/models/prefill_prepare.py"))
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    torch.manual_seed(132);hq,hk,d=16,4,128
    weight=torch.randn(2,d,device='cuda',dtype=torch.bfloat16)
    backing=torch.zeros(512,2,64,hk,d,device='cuda',dtype=torch.bfloat16)
    key,value=backing[:,0,31],backing[:,1,31]
    cases=[]
    for rows in (1,16,80,191,192):
        qkv=torch.randn(rows,(hq+2*hk)*d,device='cuda',dtype=torch.bfloat16)
        positions=(torch.arange(rows,device='cuda')*31)%4096;positions[-1]=4095
        slots=torch.arange(rows,device='cuda')*2+1
        args=(qkv,weight[0],weight[1],positions,slots,key,value,hq,hk,d,1e-6,1000000.)
        for kv_only in (False,True):
            expected_q=old.prepare_prefill(*args,kv_only=kv_only);expected=backing.clone()
            query=prepare_prefill(*args,kv_only=kv_only)
            torch.cuda.synchronize()
            torch.testing.assert_close(backing,expected)
            torch.testing.assert_close(query,expected_q)
            cases.append({'rows':rows,'kv_only':kv_only,'kv_exact':bool(torch.equal(backing,expected)),
                          'q_exact':bool(torch.equal(query,expected_q))})
        if rows==192:
            timings={}
            for name,fn in (('baseline',old.prepare_prefill),('candidate',prepare_prefill)):
                stream=torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    for _ in range(3):fn(*args)
                stream.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(16):fn(*args)
                graph.replay();torch.cuda.synchronize()
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record();graph.replay();end.record();end.synchronize()
                timings[name]=start.elapsed_time(end)*1000/16
    result={'passed':True,'cases':cases,'allocation':state['my_allocations'],'graph_us_per_call':timings}
    Path('probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
