"""Compare existing Torch GEMMs with row/column weight storage, same MLP shapes."""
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
    torch.manual_seed(713)
    config=json.loads(Path('/home/kanascale/models/Qwen3-32B/config.json').read_text())
    h,i=config['hidden_size'],config['intermediate_size']//4
    stream=torch.cuda.Stream()
    def measure(fn):
        with torch.cuda.stream(stream):
            for _ in range(3):fn()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(8):fn()
        graph.replay();torch.cuda.synchronize()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();graph.replay();b.record();b.synchronize()
        return a.elapsed_time(b)*1000/8
    results=[]
    for name,n,k in [('gate_up',2*i,h),('down',h,i)]:
        w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)
        transposed=w.t().contiguous().t()
        x=torch.randn(192,k,device='cuda',dtype=torch.bfloat16)
        out=torch.empty(192,n,device='cuda',dtype=torch.bfloat16)
        reference=torch.mm(x,w.t());torch.cuda.synchronize()
        baseline=measure(lambda:torch.mm(x,w.t(),out=out))
        candidate=measure(lambda:torch.mm(x,transposed.t(),out=out))
        delta=out.float()-reference.float()
        l2=float(delta.norm()/reference.float().norm());assert l2<0.005,l2
        results.append({'name':name,'shape':[192,n,k],'baseline_us':baseline,'candidate_us':candidate,
                        'relative_l2':l2,'max_abs':float(delta.abs().max()),'exact':bool(torch.equal(out,reference))})
    Path('weight-order-probe.json').write_text(json.dumps({'results':results,'allocations':state['my_allocations']},indent=2))
    print(json.dumps(results))


if __name__=='__main__':main()
