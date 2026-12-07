"""One qualified Qwen/H20 geometry: FA2/FA3 and ragged-boundary checks."""
import json
from pathlib import Path
import sys
import torch
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from ember.workspace_plan import prefill_float_bound_bytes, qualified_backend_files


def main():
    torch.cuda.set_device(0); torch.manual_seed(27)
    assert qualified_backend_files()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    bound = prefill_float_bound_bytes(sm,128)
    small = BatchPrefillWithPagedKVCacheWrapper(torch.empty(bound,device='cuda',dtype=torch.uint8))
    original = BatchPrefillWithPagedKVCacheWrapper(torch.empty(128*1024**2,device='cuda',dtype=torch.uint8))
    rows=[]
    for lengths in ([1], [64], [128], [3]*64, [128]+[1]*63):
        batch=len(lengths); total=sum(lengths)
        qo=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32)
        kv=torch.arange(batch+1,dtype=torch.int32)*256
        indices=torch.arange(batch*256,dtype=torch.int32)
        last=torch.full((batch,),16,dtype=torch.int32)
        kwargs=dict(num_qo_heads=16,num_kv_heads=2,head_dim_qk=128,page_size=16,
                    causal=True,q_data_type=torch.bfloat16,kv_data_type=torch.bfloat16)
        for w in (small,original):w.plan(qo,kv,indices,last,**kwargs)
        size = small.workspace_size(qo,kv,indices,last,**kwargs)[0] if small._backend=='fa2' else 0
        assert size<=bound
        q=torch.randn(total,16,128,device='cuda',dtype=torch.bfloat16)
        cache=tuple(torch.randn(batch*256,16,2,128,device='cuda',dtype=torch.bfloat16) for _ in range(2))
        small._float_workspace_buffer.fill_(255)
        a=small.run(q,cache);b=original.run(q,cache)
        torch.cuda.synchronize();torch.testing.assert_close(a,b,rtol=0,atol=0)
        rows.append({'batch':batch,'query_tokens':total,'max_query':max(lengths),
                     'backend':small._backend,'required_float_bytes':size,'exact':True})
    result={'passed':True,'sm_count':sm,'bound_bytes':bound,'checks':rows}
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
