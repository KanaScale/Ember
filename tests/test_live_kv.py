from types import SimpleNamespace

import pytest
import torch

from ember.execution.live_kv import bind_live_kv, split_pages


def setup_entry():
    # Recorded B40 FA2 layout, CPU tensors stand in for the fixed graph bindings.
    plan = [78,40,1136,16,0,320,640,1152,960,1124,0,1277952,1328,1,1]
    w = SimpleNamespace(_plan_info=plan, _backend='fa2',
                        _int_workspace_buffer=torch.full((1406,),255,dtype=torch.uint8),
                        _pin_memory_int_workspace_buffer=torch.full((1406,),255,dtype=torch.uint8))
    e = SimpleNamespace(batch=40, decode_attention=w, page_indices=torch.zeros(10240,dtype=torch.int32),
                        page_indptr=torch.zeros(41,dtype=torch.int32),last_page_len=torch.zeros(40,dtype=torch.int32))
    x = SimpleNamespace(tensor_core_decode=True,model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=16)),
                        cache=SimpleNamespace(geometry=SimpleNamespace(kv_heads=2,block_size=16)))
    return x,e


@pytest.mark.parametrize('pages', [[256]*39,[256]*36,[8]*39,[1,19,123,251]*9,[256,1,2,3,4,5],[1]])
def test_live_plan_uses_pages_and_masks_padding(pages):
    x,e=setup_entry()
    p=bind_live_kv(x,{40:e})[40]
    for counts in ([256]*39,pages):
        live=len(counts)
        ptr=[0]
        for count in counts+[1]*(40-live):
            ptr.append(ptr[-1]+count)
        indices=torch.arange(ptr[-1],dtype=torch.int32)
        p.upload(e,live,torch.tensor(ptr,dtype=torch.int32),indices,torch.ones(40,dtype=torch.int32))
        chunk=next(c for c in range(8,257) if sum((n+c-1)//c for n in counts)<=78)
        assert split_pages(counts,78,8)==chunk
        a=p.device
        def field(k,n):
            start=p.layout[k]
            return a[start:start+4*n].view(torch.int32).tolist()
        assert field(2,1)==[40] and field(9,1)==[chunk*16]
        offsets=[0]
        work=[]
        for i,n in enumerate(counts):
            work.extend((i,0,j) for j in range((n+chunk-1)//chunk))
            offsets.append(len(work))
        offsets += [len(work)]*(40-live)
        assert field(7,41)==field(8,41)==offsets
        assert list(zip(*(field(k,len(work)) for k in (4,5,6))))==work
        assert a[1328:].tolist()==[1]*len(work)+[0]*(78-len(work))
        assert e.page_indptr.tolist()==ptr and torch.equal(e.page_indices[:len(indices)],indices)
    assert p.calls==2


def test_skip_unsupported_plans():
    x,e=setup_entry()
    x.tensor_core_decode=False
    assert not bind_live_kv(x,{40:e})
    x.tensor_core_decode=True
    for index,value in ((14,0),(13,0),(3,4),(0,39)):
        x,e=setup_entry()
        e.decode_attention._plan_info[index]=value
        assert not bind_live_kv(x,{40:e})
