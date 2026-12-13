"""Single-device VMM/remap correctness probe inside a verified GPU lease."""
import json
import sys
from pathlib import Path
import torch
from ember.cache.kv_cache import CacheGeometry, PagedKVStore


def main():
    torch.cuda.set_device(0)
    cache=PagedKVStore(CacheGeometry(64,4993,16,2,128),device='cuda',dtype=torch.bfloat16,elastic=True)
    vmm=cache.virtual
    assert cache.key.data_ptr()==vmm.base
    group=vmm.plan.blocks_per_group
    slots=torch.tensor([group*16,(group+1)*16],device='cuda')
    pointers=(cache.key.data_ptr(),cache.value.data_ptr())
    vmm.update({'commit':[1],'release':[]})
    torch.cuda.synchronize()
    values=torch.ones((2,2,128),device='cuda',dtype=torch.bfloat16)
    for layer in range(64):cache.write(layer,slots,values*(layer+1),values*(-layer-1))
    graph=torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        output=cache.key[63].index_select(0,slots)+cache.value[0].index_select(0,slots)
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(output,torch.full_like(output,63),rtol=0,atol=0)
    peak=vmm.report()
    vmm.update({'commit':[],'release':[1]})
    reclaimed=vmm.report()
    vmm.update({'commit':[1],'release':[]})
    # Explicit diagnostic zero remains available; fresh backing has no contents.
    vmm.zero((1,))
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(output,torch.zeros_like(output),rtol=0,atol=0)
    for layer in range(64):cache.write(layer,slots,values*5,values*2)
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(output,torch.full_like(output,7),rtol=0,atol=0)
    assert pointers==(cache.key.data_ptr(),cache.value.data_ptr())
    # COW uses strided layer planes; copy between independently mapped groups.
    from ember.scheduling.scheduler import PageCopy
    vmm.update({'commit':[2],'release':[]})
    cache.copy_pages((PageCopy(group,2*group,2),))
    for tensor in (cache.key,cache.value):
        torch.testing.assert_close(tensor[:,2*group*16:2*group*16+2],
                                   tensor[:,group*16:group*16+2],rtol=0,atol=0)
    torch.cuda.synchronize()
    graph.reset()
    result={'passed':True,'plan':vmm.plan.description(),'peak':peak,'reclaimed':reclaimed,
            'remap_graph_exact':True,'pointers_stable':True,'cross_group_cow_exact':True}
    cache.close()
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
