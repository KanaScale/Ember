"""CPU invariants for elastic grouped windows, including COW and relay lifetimes."""
import json
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest
import torch

from ember.cache.kv_cache import CacheGeometry
from ember.cache.window_plan import WindowPlan, WindowTracker
from ember.cache.window_memory import WindowMemory, ReclaimingKVStore
from ember.cache.window_schedule import WindowScheduler
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import _model_identity
from ember.scheduling.scheduler import Request


def scheduler(page=4,width=2,spans=(0,5,11),blocks=32):
    s=WindowScheduler(max_batch=4,max_context=128,block_size=page,num_blocks=blocks,paged_context=True)
    t=WindowTracker(s,dict(blocks_per_group=width,spans=spans))
    s.configure_budget(t,(blocks+width-1)//width)
    return s,t


def test_window_identity_and_load(tmp_path):
    args=dict(model=str(tmp_path),world_size=2,attention='flashinfer',decode_fastpath=True,
              elastic_kv=True,device_memory_budget_mib=8192)
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='qwen3',num_hidden_layers=2)))
    baseline=ParallelConfig(**args)
    assert 'reclaim_windows' not in baseline.compatibility()
    with pytest.raises(ValueError,match='local attention'):
        _model_identity(ParallelConfig(**args,reclaim_windows=True))
    with pytest.raises(ValueError,match='elastic'):
        ParallelConfig(str(tmp_path),reclaim_windows=True)
    config=ParallelConfig(**args,attention_windows=(0,5),reclaim_windows=True)
    record=_model_identity(config)
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=record)))
    loaded=ParallelConfig(**args,mode='load',archive=str(tmp_path))
    assert loaded.reclaim_windows and loaded.compatibility()==config.compatibility()
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=_model_identity(baseline))))
    old=ParallelConfig(**args,mode='load',archive=str(tmp_path))
    assert not old.reclaim_windows and old.compatibility()==baseline.compatibility()


@pytest.mark.parametrize('layers,heads,dtype',[(64,2,1),(64,4,2),(28,4,2),(3,2,2)])
def test_physical_ranges(layers,heads,dtype):
    g=CacheGeometry(layers,16385,16,heads,128)
    windows=tuple(0 if i%2==0 else 1024 for i in range(layers))
    plan=WindowPlan.build(g,windows,dtype,2**21)
    end=0
    for off,n in sorted(r for i in range(plan.groups) for r in plan.ranges(i)):
        assert end==off and off%plan.granularity==n%plan.granularity==0
        end=off+n
    assert end==plan.virtual_bytes and plan.blocks_per_group==plan.pages
    if (layers,heads,dtype)==(64,2,1):
        assert plan.pages==64 and plan.group_bytes==32*2**20


def test_grouped_views_and_partial_copy(monkeypatch):
    from ember.cache import window_memory
    g=CacheGeometry(5,12,4,2,8)
    spans=(5,0,11,0,5)
    plan=WindowPlan(5,12,4*2*8*4,1,spans,(0,5,11),(2,2,1),2)
    storage=torch.full((plan.virtual_bytes//4,),-1.)
    bands=plan.views(storage,g)
    fake=Obj(plan=plan,bands=bands,close=lambda:None)
    monkeypatch.setattr(window_memory,'WindowMemory',lambda *args:fake)
    c=ReclaimingKVStore(g,device='cpu',dtype=torch.float32,windows=spans)
    for i in range(g.layers):
        x=torch.full((3,2,8),float(i))
        c.write(i,torch.arange(8,11),x,x+10)
    c.copy_pages([Obj(source=2,destination=5,tokens=3)])
    for i in range(g.layers):
        k,v=c.paged(i)
        assert (k[5,:3]==i).all() and (v[5,:3]==i+10).all()
        assert (k[5,3]==-1).all() and (v[5,3]==-1).all()
        assert c.paged(i).window==spans[i]
    c.close()


def test_stale_suffix_and_repeated_prompt():
    s,t=scheduler()
    key=tuple(range(46))
    s.submit(Request('a',key,3))
    s._admit()
    c=s.plan_chunk('a',48)
    t.take()
    s.complete_chunk(c,1)
    delta=t.take()
    assert (1,4) in delta['retire_windows'] and (2,4) not in delta['retire_windows']
    assert not any(i==0 or g==0 for i,g in t.cold)
    assert s.prefix.match(key,record=False)[0]==45
    assert s.prefix.match(key[:18],record=False)==(0,())
    assert t.reusable(46,s.get('a').blocks)
    s.abort('a')
    s.prefix.clear()
    t.take()
    assert not t.cold and s.blocks.free_count==31
    s.submit(Request('new',key,1))
    s._admit()
    c=s.plan_chunk('new',48)
    t.take()
    assert not any(t.invalid.values())


def test_shared_suffix_and_copy_pins():
    s,t=scheduler(spans=(0,4))
    key=tuple(range(32))
    s.submit(Request('a',key,2))
    s._admit()
    c=s.plan_chunk('a',12)
    t.take()
    s.complete_chunk(c,None)
    s.submit(Request('b',key[:10]+(66,77),2))
    s._admit()
    b=s.get('b')
    assert b.processed==10
    c=s.plan_chunk('a',20)
    t.take()
    s.complete_chunk(c,1)
    t.take()
    assert (1,1) not in t.cold
    assert s._ensure(b,b.processed+1,set())
    copies=s._take_copies()
    assert len(copies)==1 and copies[0].source==3
    t.take()
    assert (1,1) not in t.cold
    s.complete_copies(copies)
    s.abort('b')
    t.take()
    assert (1,1) in t.cold
    s.abort('a')
    s.prefix.clear()
    t.take()
    assert not t.copy_pins and not t.cold


def test_reusing_one_page_does_not_revalidate_the_rest():
    s,t=scheduler(spans=(0,4))
    t.retain(2)
    t.retain(3)
    t.take()
    for b in (2,3):
        t._expire(1,1,b)
    assert t.take()['retire_windows']==[(1,1)]
    t.drop(2)
    t.retain(2)
    assert t.take()['restore_windows']==[(1,1)]
    assert t.reusable(4,(2,)) and not t.reusable(4,(3,))


def test_mapping_aliases_and_byte_accounting(monkeypatch):
    memory=object.__new__(WindowMemory)
    memory.plan=WindowPlan(2,12,16,1,(0,4),(0,4),(1,1),2)
    memory.base=0x600000000000
    memory.prop=Obj(location=None)
    memory.access=Obj(flags=3)
    memory.mapped=set()
    memory.cold=set()
    memory.zero_handles={}
    memory.retired=memory.restored=memory.peak_bytes=memory.commits=memory.releases=0
    maps,live={},set()
    handles=iter(range(1,100))
    def create(*args):
        h=next(handles)
        live.add(h)
        return 0,h
    def bind(ptr,size,off,h,flags):
        assert ptr not in maps and h in live
        maps[ptr]=h
        return (0,)
    def unmap(ptr,size):
        maps.pop(ptr)
        return (0,)
    def release(h):
        live.remove(h)
        return (0,)
    memory.cuda=Obj(cuMemMap=bind,cuMemUnmap=unmap,cuMemCreate=create,cuMemRelease=release,
                    CUmemAccessDesc=Obj,CUmemAccess_flags=Obj(CU_MEM_ACCESS_FLAGS_PROT_READ=1),
                    cuMemSetAccess=Mock(return_value=(0,)),cuMemsetD8Async=Mock(return_value=(0,)))
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:Mock(cuda_stream=1))
    memory.update(dict(commit=[0,1,2,3],release=[]))
    original=maps.copy()
    memory.update(dict(commit=[],release=[],retire_windows=[(1,1),(1,2),(1,3)]))
    assert len(set(maps.values()))==6
    assert memory.report()['group_resident_bytes']==[256,128]
    assert memory.report()['resident_bytes']==384
    assert memory.report()['peak_resident_bytes']==512
    assert all(maps[p]==original[p] for p in (memory.addresses(i)[0] for i in range(4)))
    memory.update(dict(commit=[],release=[2],restore_windows=[(1,3)]))
    memory.update(dict(commit=[],release=[1],restore_windows=[]))
    assert not live and not memory.cold
    memory.update(dict(commit=[],release=[0,3]))
    assert not maps and memory.report()['resident_bytes']==0

def test_save_group_contract_roundtrip():
    g=CacheGeometry(64,16385,16,2,128)
    windows=(0,1024)*32
    plan=WindowPlan.build(g,windows,1,2**21)
    record=json.loads(json.dumps(plan.description()))
    assert WindowPlan.restore(record,g,windows,1,2**21)==plan
    for change in (dict(version=4),dict(widths=[31,33]),dict(blocks_per_group=63)):
        with pytest.raises(ValueError,match='saved window plan'):
            WindowPlan.restore({**record,**change},g,windows,1,2**21)


@torch.inference_mode()
def test_attention_after_physical_reclamation(monkeypatch):
    from ember.cache.layer_attention import WindowedKVStore
    from ember.cache import window_memory
    from ember.models.qwen3 import Attention,Qwen3Config
    torch.manual_seed(36)
    g=CacheGeometry(3,32,4,2,4)
    spans=(5,0,11)
    plan=WindowPlan(3,32,128,1,spans,(0,5,11),(1,1,1),2)
    raw=torch.zeros(plan.virtual_bytes//4)
    bands=plan.views(raw,g)
    monkeypatch.setattr(window_memory,'WindowMemory',lambda *args:Obj(plan=plan,bands=bands))
    cache=ReclaimingKVStore(g,device='cpu',dtype=torch.float32,windows=spans)
    ref=WindowedKVStore(g,device='cpu',dtype=torch.float32,windows=spans)
    attn=Attention(Qwen3Config(64,16,32,3,4,2,4,1e-6,10000.,False,False))
    s,t=scheduler()
    request=Request('a',tuple(range(46)),17)
    s.submit(request)
    s._admit()
    x=torch.randn(62,16)
    def apply():
        delta=t.take() or {}
        for band,group in delta.get('retire_windows',()):
            off,size=plan.ranges(group)[band]
            raw[off//4:(off+size)//4].zero_()
    for limit in (15,11,20):
        ch=s.plan_chunk('a',limit)
        apply()
        pos=torch.arange(ch.start,ch.start+len(ch.token_ids))
        args=(pos,torch.tensor(ch.write_slots),torch.tensor(ch.past_slots,dtype=torch.long))
        for layer in range(3):
            a=attn.prefill_chunk(x[pos],layer,*args,cache)
            b=attn.prefill_chunk(x[pos],layer,*args,ref)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        s.complete_chunk(ch,7 if ch.sample else None)
    for i in range(46,62):
        step=s.plan_iteration(chunk_size=4,token_budget=8)
        apply()
        task,=step.decode.tasks
        ctx=torch.tensor([s._slot(request,j) for j in range(i+1)])[None,:]
        args=(torch.tensor([i]),torch.tensor([task.write_slot]),ctx,torch.tensor([i+1]))
        for layer in range(3):
            a=attn(x[i:i+1],layer,*args,cache)
            b=attn(x[i:i+1],layer,*args,ref)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        pending=s.submit_decode(step.decode,i)
        apply()
        s.resolve_decode(pending,{'a':7})
    assert t.retired>=6 and not s.has_work


def test_restart_discards_expiration_cursor():
    s,t=scheduler()
    r=Request('a',tuple(range(48)),2)
    s.submit(r)
    s._admit()
    c=s.plan_chunk('a',32)
    t.take()
    s.complete_chunk(c,None)
    t.take()
    assert r.window_cursor
    s.blocks.release('a')
    del s._active['a']
    r.blocks,r.processed=(),0
    s._enqueue(r)
    assert not r.window_cursor
    s.prefix.clear()
    t.take()
    s._admit()
    c=s.plan_chunk('a',32)
    t.take()
    s.complete_chunk(c,None)
    assert t.take()['retire_windows']
