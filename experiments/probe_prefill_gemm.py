"""One shape, bounded SAVE-side algorithm search; graph replay microprobe only."""
import ctypes as C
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
    model=json.loads(Path('/home/kanascale/models/Qwen3-32B/config.json').read_text())
    m,n,k=192,2*model['intermediate_size']//4,model['hidden_size']
    weight=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    output=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    workspace=torch.empty(32*1024*1024,device='cuda',dtype=torch.uint8)
    lib=C.CDLL(str(Path('probe.so').resolve()))
    lib.make_plan.argtypes=[C.c_int,C.c_int,C.c_int,C.c_size_t,C.c_int];lib.make_plan.restype=C.c_void_p
    lib.plan_count.argtypes=[C.c_void_p];lib.plan_count.restype=C.c_int
    lib.execute.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p]
    lib.execute.restype=C.c_int
    lib.destroy_plan.argtypes=[C.c_void_p]
    plan=lib.make_plan(m,n,k,workspace.numel(),16);assert plan
    stream=torch.cuda.Stream()
    def run(choice):
        status=lib.execute(plan,choice,weight.data_ptr(),x.data_ptr(),output.data_ptr(),
            workspace.data_ptr(),workspace.numel(),stream.cuda_stream)
        assert status==0,status
    def measure(fn):
        with torch.cuda.stream(stream):
            for _ in range(3):fn()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(8):fn()
        graph.replay();torch.cuda.synchronize()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();graph.replay();end.record();end.synchronize()
        return start.elapsed_time(end)*1000/8
    torch.cuda.synchronize()
    reference=torch.mm(x,weight.t())
    baseline=measure(lambda:torch.mm(x,weight.t(),out=output))
    results=[]
    for choice in range(lib.plan_count(plan)):
        with torch.cuda.stream(stream):run(choice)
        stream.synchronize()
        difference=(output.float()-reference.float())
        relative_l2=float(difference.norm()/reference.float().norm())
        maximum=float(difference.abs().max())
        assert relative_l2<0.005,(choice,relative_l2,maximum)
        timing=measure(lambda:run(choice))
        results.append({'choice':choice,'us':timing,'relative_l2':relative_l2,'max_abs':maximum,
                        'exact':bool(torch.equal(output,reference))})
    lib.destroy_plan(plan)
    result={'shape':[m,n,k],'baseline_us':baseline,'choices':results,'allocation':state['my_allocations']}
    Path('probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
