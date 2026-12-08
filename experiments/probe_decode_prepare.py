"""Audited-device local correctness and a single CUDA-event interval per arm."""
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime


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
    from flashinfer.rope import apply_rope_pos_ids
    from ember.models.prepared_norm import PreparedNorm
    from ember.models.prefill_prepare import prepare_prefill
    torch.manual_seed(731)
    norm=PreparedNorm('cuda');hq,hk,d=16,2,128
    qw=torch.randn(d,device='cuda',dtype=torch.bfloat16)
    kw=torch.randn_like(qw)
    backing=torch.zeros(512,2,64,hk,d,device='cuda',dtype=torch.bfloat16)
    key,value=backing[:,0,31],backing[:,1,31]
    cases=[]
    for rows in (1,16):
        qkv=torch.randn(rows,(hq+2*hk)*d,device='cuda',dtype=torch.bfloat16)
        pos=(torch.arange(rows,device='cuda')*127+2048)%4096
        slots=torch.arange(rows,device='cuda')*2+1
        def original():
            q,k,v=qkv.split((hq*d,hk*d,hk*d),dim=-1)
            q=norm.rmsnorm(q.reshape(-1,d),qw,1e-6).view(rows,hq,d)
            k=norm.rmsnorm(k.reshape(-1,d),kw,1e-6).view(rows,hk,d)
            q,k=apply_rope_pos_ids(q,k,pos,interleave=False,rope_theta=1000000.)
            key.index_copy_(0,slots,k);value.index_copy_(0,slots,v.view(rows,hk,d))
            return q
        def candidate():
            return prepare_prefill(qkv,qw,kw,pos,slots,key,value,hq,hk,d,1e-6,1000000.)
        expected=original();ek=key.index_select(0,slots);ev=value.index_select(0,slots)
        actual=candidate();ak=key.index_select(0,slots);av=value.index_select(0,slots)
        torch.cuda.synchronize()
        row={'rows':rows,'key_stride':key.stride(0)}
        for name,a,b in (('q',actual,expected),('k',ak,ek),('v',av,ev)):
            row[name]={'max_abs':(a.float()-b.float()).abs().max().item(),'different':int((a!=b).sum())}
            try:torch.testing.assert_close(a,b);row[name]['default_close']=True
            except AssertionError:row[name]['default_close']=False
        torch.testing.assert_close(actual,expected,rtol=.02,atol=.02)
        torch.testing.assert_close(ak,ek,rtol=.02,atol=.02)
        torch.testing.assert_close(av,ev,rtol=0,atol=0)
        cases.append(row)
        if rows==16:
            times={}
            for name,fn in (('baseline',original),('candidate',candidate)):
                for _ in range(3):fn()
                torch.cuda.synchronize();begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(16):fn()
                end.record();end.synchronize();times[name]=begin.elapsed_time(end)*1000/16
    result={'cases':cases,'microseconds_per_call':times,'norm_contract':norm.contract,
            'allocation':state['my_allocations'],'device':'physical GPU 4'}
    Path('probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
