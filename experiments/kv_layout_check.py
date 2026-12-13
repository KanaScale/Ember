"""Verify paged attention strides including the far end of the reserved VA."""
import json
import sys
from pathlib import Path
import torch
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
from ember.cache.kv_cache import CacheGeometry,PagedKVStore


def main():
    torch.cuda.set_device(0);torch.manual_seed(92)
    cache=PagedKVStore(CacheGeometry(64,4993,16,2,128),device='cuda',dtype=torch.bfloat16,elastic=True)
    pages=(1,33,257,4992)
    groups={p//cache.virtual.plan.blocks_per_group for p in pages}-{0}
    cache.virtual.update({'commit':sorted(groups),'release':[]})
    slots=torch.tensor([p*16+i for p in pages for i in range(16)],device='cuda')
    query=torch.randn(1,16,128,device='cuda',dtype=torch.bfloat16)
    keys=torch.randn(64,2,128,device='cuda',dtype=torch.bfloat16)
    values=torch.randn_like(keys)
    scratch=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    wrapper=BatchDecodeWithPagedKVCacheWrapper(scratch,kv_layout='NHD')
    def plan(indices):
        wrapper.plan(torch.tensor([0,4],dtype=torch.int32),torch.tensor(indices,dtype=torch.int32),
            torch.tensor([16],dtype=torch.int32),16,2,128,16,q_data_type=torch.bfloat16)
    checks=[]
    for layer in (0,63):
        cache.write(layer,slots,keys,values)
        plan(pages);actual=wrapper.run(query,cache.paged(layer)).clone()
        plan((0,1,2,3));reference=wrapper.run(query,(keys.view(4,16,2,128),values.view(4,16,2,128)))
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
        checks.append({'layer':layer,'exact':True})
    torch.cuda.synchronize()
    result={'passed':True,'pages':pages,'key_stride':cache.key.stride(),
            'paged_stride':cache.paged(0)[0].stride(),'checks':checks,'residency':cache.virtual.report()}
    cache.close();Path(sys.argv[1]).write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
