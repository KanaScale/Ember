"""Check that skipping Q preserves every KV write, including interleaved layers."""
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
        prepare_prefill(*args);expected=backing.clone()
        key.index_fill_(0,slots,float('nan'));value.index_fill_(0,slots,float('nan'))
        query=prepare_prefill(*args,kv_only=True)
        torch.cuda.synchronize()
        torch.testing.assert_close(backing,expected,rtol=0,atol=0)
        assert query.numel()==0
        cases.append({'rows':rows,'max_position':4095,'key_stride':key.stride(0),'all_backing_exact':True})
    result={'passed':True,'cases':cases,'allocation':state['my_allocations']}
    Path('probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
