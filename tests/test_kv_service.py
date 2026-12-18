from types import SimpleNamespace as Obj
import pytest
from ember.cache.transfer import KVTicket, KVLayout, locate
from ember.scheduling.scheduler import Scheduler,Request


def test_ticket_lifetime_and_identity():
    from dataclasses import replace
    layout = KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    with KVTicket(layout,(1,2,3,4,5)) as t:
        assert t.size==256
        with pytest.raises(ValueError):
            t.check(layout)
        t.ready=True
        with pytest.raises(ValueError):
            t.check(replace(layout,identity='different'))
    with pytest.raises(ValueError):
        t.check(layout)


def test_canonical_planes_and_unused_tail():
    import torch
    from ember.cache.kv_cache import PagedKVStore,CacheGeometry
    from ember.cache.transfer_worker import pack,planes
    from ember.cache.latent import LatentKVStore,LatentLayout
    for cache in (PagedKVStore(CacheGeometry(2,5,4,2,8),device='cpu',dtype=torch.bfloat16),
                  LatentKVStore(LatentLayout(2,5,4,2,8,4,8,4),device='cpu')):
        a,b = planes(cache)
        a.fill_(12)
        b.fill_(14)
        for t,v in zip(pack(cache,torch.tensor([3,1]),2),(12,14)):
            assert (t[:,:1]==v).all() and (t[:,1,:2]==v).all()
            assert not t[:,1,2:].any()


def test_host_capacity_and_key_isolation():
    from ember.cache.host_prefix import HostPrefix
    layout = KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    e = Obj(kv_layout=lambda:layout)
    c = HostPrefix(e,1)
    a = Request('a',tuple(range(10)),1)
    c.remember(a)
    assert not c.waiting and c.bypassed==1
    a.host_rows=8
    c.remember(a)
    c.remember(Request('b',tuple(range(9)),1,adapter='other'))
    assert list(c.waiting)==[tuple(range(8))]
    with pytest.raises(ValueError):
        HostPrefix(e,-1)


def test_routing_affinity_load_and_namespace():
    from ember.distributed.routing import CacheRouter,cached_tokens
    ss = [Scheduler(max_batch=2,max_context=64,block_size=4,num_blocks=16) for _ in range(2)]
    prompt=tuple(range(16))
    ss[0].submit(Request('x',prompt,1))
    ss[0]._admit()
    ss[0].complete_chunk(ss[0].plan_chunk('x',16),1)
    r=CacheRouter(2)
    pool=Obj(replicas=[Obj(scheduler=s) for s in ss],_pending=[0,0],_next=1,dp_size=2)
    assert cached_tokens(ss[0],prompt)==12 and not cached_tokens(ss[0],prompt,'adapter')
    assert r.select(pool,[0,1],prompt,32,None)==(0,36)
    assert r.select(pool,[0,1],prompt,32,None)==(1,48)
    ss[0].prefix.clear()
    assert not cached_tokens(ss[0],prompt)


def test_host_admission_requires_reuse_and_keeps_full_pages_only():
    from ember.cache.host_prefix import HostPrefix
    layout = KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    s=Scheduler(max_batch=1,max_context=32,block_size=4,num_blocks=16)
    cache=HostPrefix(Obj(scheduler=s,kv_layout=lambda:layout),1)
    key=tuple(range(8))
    r=Request('r',key,1)
    cache.admit(r)
    assert not getattr(r,'host_rows',0)
    s.submit(r)
    s._admit()
    s.complete_chunk(s.plan_chunk('r',8),1)
    for other,n in ((key,8),(key+(10,11),8),(key[:6]+(10,),0),(key[:4],0),((9,)*8,0)):
        req=Request('n',other,1)
        cache.admit(req)
        assert getattr(req,'host_rows',0)==n


@pytest.mark.parametrize('fail',[False,True])
def test_export_survives_eviction_and_releases_all_pages(monkeypatch,fail):
    from ember.cache.transfer import ship
    layout=KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    s=Scheduler(max_batch=2,max_context=32,block_size=4,num_blocks=9)
    tokens=tuple(range(8))
    for key in ('send','stopped'):
        r=Request(key,tokens,1)
        r.retain_for_export=True
        s.submit(r)
        s._admit()
        s.complete_chunk(s.plan_chunk(key,8),1)
        s.prefix.clear()
    assert s.blocks.free_count==4 and not locate(s,tokens)
    def send(engine,rows,upload):
        assert rows[0][1]==s.blocks.blocks_for('send')
        if fail:
            raise OSError('copy failed')
    monkeypatch.setattr('ember.cache.transfer.dispatch_many',send)
    def export():
        return ship(Obj(scheduler=s,kv_layout=lambda:layout),[('send',tokens)],None,['send','stopped'])
    if fail:
        with pytest.raises(OSError):
            export()
    else:
        export()[0].close()
    assert s.blocks.free_count==8


def test_handoff_starts_at_decode(monkeypatch):
    from ember.distributed.disaggregated import Handoff
    from ember.cache.kv_residency import KVResidencyTracker
    s=Scheduler(max_batch=2,max_context=32,block_size=4,num_blocks=16)
    s.configure_budget(KVResidencyTracker(4),4)
    r=Request('split',tuple(range(9)),4,generated=[21])
    calls=[]
    ticket=Obj(tokens=r.prompt_tokens,size=384,layout=Obj(page_bytes=128),close=lambda:calls.append('close'))
    r.handoff=Handoff(Obj(),ticket)
    monkeypatch.setattr('ember.cache.transfer.dispatch',lambda engine,t,blocks,upload:calls.append((blocks,upload)))
    s.submit(r)
    step=s.plan_iteration(token_budget=8,chunk_size=4)
    assert not step.prefills and len(step.decode.tasks)==1
    assert step.decode.tasks[0].position==9 and calls==[((1,2,3),True),'close']
    s.complete(step.decode,{'split':22})
    assert r.generated==[21,22]


def test_batch_handoff_only_groups_admitted_pages(monkeypatch):
    from ember.distributed.disaggregated import Handoff
    from ember.cache.kv_residency import KVResidencyTracker
    s=Scheduler(max_batch=2,max_context=32,block_size=4,num_blocks=16)
    s.configure_budget(KVResidencyTracker(4),4)
    calls=[]
    def upload(engine,rows,upload):
        assert upload
        calls.append([pages for ticket,pages in rows])
    monkeypatch.setattr('ember.cache.transfer.dispatch_many',upload)
    for i in range(3):
        r=Request(str(i),tuple(range(5)),2,generated=[21])
        t=Obj(tokens=r.prompt_tokens,size=256,layout=Obj(page_bytes=128),close=lambda:calls.append('done'))
        r.handoff=Handoff(None,t)
        s.submit(r)
    step=s.plan_iteration(token_budget=8,chunk_size=4)
    assert calls==[[(1,2),(3,4)],'done','done'] and not step.prefills
    assert [t.position for t in step.decode.tasks]==[5,5]
    s.complete(step.decode,{'0':22,'1':23})
    step=s.plan_iteration(token_budget=8,chunk_size=4)
    assert [t.request_id for t in step.decode.tasks]==['2']
    assert len(calls)==5 and calls[-1]=='done'


def test_pool_routes_around_failed_and_retiring_workers():
    from ember.distributed.replica_pool import ReplicaPool
    from threading import Lock
    p = object.__new__(ReplicaPool)
    p._state,p._closing,p._lock='ready',False,Lock()
    p.dp_size=p._target=3
    p._retired={1}
    p._pending,p._next=[0,0,0],0
    p.replicas=[Obj(state='failed'),Obj(state='ready'),Obj(state='ready')]
    assert p._choose()==2
    p._target=2
    with pytest.raises(RuntimeError):
        p._choose()


def test_decode_assistance_tracks_active_rows():
    from ember.distributed.disaggregated import SplitServing
    pair=object.__new__(SplitServing)
    pair.config=Obj(max_batch=12)
    pair.assist=True
    pair.local,pair.remote=0,5
    assert not pair._assist(1)
    pair.remote=6
    assert pair._assist(1)
    pair.local=5
    assert pair._assist(1) and not pair._assist(2)
    pair.assist=False
    assert not pair._assist(1)


def test_split_reclaims_a_chunk_without_preempting():
    from ember.distributed.disaggregated import SplitServing
    from ember.cache.kv_residency import KVResidencyTracker
    s=Scheduler(max_batch=2,max_context=32,block_size=4,num_blocks=9)
    s.configure_budget(KVResidencyTracker(3),3)
    def group(device):
        return Obj(scheduler=s,devices=[device],kv_layout=lambda:1,tokenizer=None,stop_tokens=None,
                   memory_budget=True,config=Obj(lifetime_admission=False,max_batch=2))
    target=group(1)
    target.scheduler=Scheduler(max_batch=2,max_context=32,block_size=4,num_blocks=9)
    pair=SplitServing(group(0),target)
    assert not target.scheduler.shared_decode_kv
    try:
        for i in range(3):
            key=str(i)
            s.submit(Request(key,tuple(range(16*i,16*i+16)),1))
            step=s.plan_iteration(token_budget=16,chunk_size=16)
            chunk,=step.prefills
            assert len(chunk.token_ids)==16
            s.complete_chunk(chunk,1)
        assert s.graph_stats['expanded_chunks'] and not s.preemptions
    finally:
        pair.close()
    assert s.graph_stats is None and target.scheduler.shared_decode_kv


def test_staging_pins_only_until_decode_has_consumed():
    from ember.cache.transfer import Staging
    from pathlib import Path
    layout=KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    pool=Staging()
    def lease(n):
        ticket=KVTicket(layout,tuple(range(n)),pool)
        ticket.ready=True
        return ticket
    a,b,c=lease(8),lease(7),lease(8)
    assert a.slot!=b.slot and c.slot is None
    path=Path(a.directory.name)
    a.close()
    a.close()
    d=lease(7)
    assert d.directory.name==str(path) and pool.reuses==1
    d.close()
    e=lease(12)
    assert not path.exists() and e.size==384
    for t in (b,c,e):
        t.close()
    pool.close()


def test_full_and_partial_lookup():
    s=Scheduler(max_batch=1,max_context=32,block_size=4,num_blocks=16)
    r=Request('r',tuple(range(9)),1)
    s.submit(r)
    s._admit()
    s.complete_chunk(s.plan_chunk('r',9),1)
    assert len(locate(s,r.prompt_tokens))==3 and len(locate(s,r.prompt_tokens[:6]))==2
    assert not locate(s,(1,2,3))
