from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from ember.scheduling.scheduler import Scheduler,Request
from ember.scheduling.sampling import Sampler, step
from ember.scheduling.speculation import Speculation, mixed_step, proposal_widths
from ember.distributed.config import ParallelConfig


def fixture(temp=0.):
    sched=Scheduler(max_batch=8,max_context=32,num_blocks=24,block_size=8)
    c=ParallelConfig('m',max_batch=8,max_context=32,prefill_chunk_size=8,decode_fastpath=True,
                     operator_resources=True,prefill_decode_overlap=True,mixed_speculation=True)
    e=SimpleNamespace(scheduler=sched,config=c,_chunk_steps=0,_sampling={},_speculating=1,
                      _pending_decode=None,_adapter_slots=None,_publish=lambda *a:None)
    e._complete_step=sched.complete
    regular=Request('regular',(3,),5)
    speculative=Request('spec',(1,),6)
    speculative.sampler=Sampler(None,6,[1],[5],temperature=temp,top_k=1,seed=8)
    speculative.sampler.speculation=Speculation(e,speculative,3,None)
    e._sampling['spec']=speculative.sampler
    for r in [regular,speculative]:
        sched.submit(r)
    sched.complete(sched.plan(),dict(regular=4,spec=1))
    sched.submit(Request('long',(1,2,3,4,5,3),5))
    sched.submit(Request('final',(2,1),4))
    return e,dict(token_budget=12,chunk_size=3)


def test_projection_and_progress():
    e,opts=fixture()
    def rpc(op,**kw):
        assert op=='sample_batch'
        assert [c.request_id for c in kw['chunks']]==['spec','long','final']
        assert kw['ordinary'].tasks[0].request_id=='regular'
        assert [len(c.token_ids) for c in kw['chunks']]==[2,3,2]
        assert kw['verify_rows']==[0,1,6]
        return [dict(verified=[1,2,4],ordinary=[3])]
    e._rpc=rpc
    step(e,opts)
    s=e.scheduler
    assert s.get('spec').generated==[1,1,2]
    assert s.get('regular').generated==[4,3]
    # One cached prefix token precedes the three new rows.
    assert s.get('long').processed==4 and not s.get('long').generated
    assert s.get('final').generated==[4]
    assert s.get('spec').sampler.speculation.stats['ordinary_rows']==1
    assert e._chunk_steps==2


def test_eager_keeps_ordinary_on_existing_path():
    e,opts=fixture()
    e.config=replace(e.config,mode='eager')
    it=e.scheduler.plan_iteration(**opts)
    def rpc(op,**kw):
        assert op=='sample_batch' and kw['ordinary'] is None
        return [dict(verified=[1,2,4])]
    e._rpc=rpc
    pending,chunks=mixed_step(e,replace(it.decode,copies=it.copies),it.prefills,opts)
    assert [t.request_id for t in pending.tasks]==['regular'] and not chunks
    assert e.scheduler.get('regular').generated==[4]


def test_mixed_rollback_and_rejection():
    e,opts=fixture(1.)
    s=e.scheduler
    it=s.plan_iteration(**opts)
    plan=replace(it.decode,copies=it.copies)
    req=s.get('spec')
    before=req.sampler.rng.bit_generator.state
    rows=np.eye(6,dtype=np.float32)[[2,0,4]]
    e._rpc=lambda *a,**kw:[dict(scores=rows.tobytes()[:-1],ordinary=[3])]
    assert mixed_step(e,plan,it.prefills,opts)==(plan,it.prefills)
    assert req.sampler.rng.bit_generator.state==before
    assert [s.get(k).processed for k in ('regular','spec','long','final')]==[1,1,1,0]
    e._rpc=lambda *a,**kw:[dict(scores=rows.tobytes(),ordinary=[3])]
    pending,chunks=mixed_step(e,plan,it.prefills,opts)
    assert not pending.tasks and not chunks
    assert req.generated==[1,2] and req.processed==2
    assert s.get('final').generated==[4]
    assert req.sampler.speculation.stats['accepted']==0


def test_lookahead_causality_rejection_and_eos():
    from ember.scheduling.speculation import finish_mixed
    s=Scheduler(max_batch=8,max_context=32,num_blocks=24,block_size=8,paged_context=True)
    r=Request('p',(1,2,1),7,eos_token_id=3)
    s.submit(r)
    for _ in range(3):
        s.complete(s.plan(),{'p':2})
    plan=s.plan()
    seen=[]
    e=SimpleNamespace(scheduler=s,identity={'model':{'vocab_size':6}},_greedy_tail={'p':4},
                      _tail_steps=0,_tail_bonus=0,_publish=lambda *_:seen.append(list(r.generated)))
    def rpc(op,plan,verify):
        assert op=='sample_batch' and verify
        a,b,c=plan.tasks
        assert [t.token_id for t in plan.tasks]==[2,1,2]
        assert b.context_blocks==c.context_blocks==a.context_blocks
        assert b.write_slot==a.write_slot+1 and c.context_length==a.context_length+2
        return [dict(verified=row)]
    e._rpc=rpc
    row=[1,3]
    assert not finish_mixed(e,plan) and not seen
    row=[1,3,4]
    assert finish_mixed(e,plan)
    assert seen==[[2,1],[2,1,3]] and r.finished and r.processed==5 and e._tail_bonus==1


def test_lookahead_only_owns_mixed_rows():
    from ember.scheduling.speculation import finish_mixed, greedy_rows
    e,opts=fixture()
    s=e.scheduler
    s.paged_context=True
    e._greedy_tail={}
    for k in ('long','final'):
        s.abort(k)
    p=s.plan_iteration(**opts).decode
    assert not finish_mixed(e,p)
    r=s.get('spec')
    r.processed=7
    tasks,drafts=greedy_rows(s,p.tasks,3)
    assert not any(drafts) and len(tasks.tasks)==2


def test_verification_identity():
    import pytest
    cfg=ParallelConfig('m',mode='save',archive='a',max_batch=16,operator_resources=True,
        decode_fastpath=True,worker_prepare_overlap=True,prefill_decode_overlap=True,
        prefill_chunk_size=128,prefill_graphs=True)
    with pytest.raises(ValueError):
        replace(cfg,verification_shapes=[[17,2]])
    with pytest.raises(ValueError):
        replace(cfg,mixed_lookahead=True)
    current=replace(cfg,mixed_speculation=True,mixed_lookahead=True)
    assert cfg.compatibility()==current.compatibility()
    archived=replace(current,verification_shapes=[[8,2],[8,2]])
    assert archived.compatibility()['verification_shapes']==[[8,2]]
    assert 'verification_shapes' not in cfg.compatibility()


def test_capacity_and_archive():
    e,_=fixture()
    assert replace(e.config,mixed_speculation=False).compatibility()==e.config.compatibility()
    a=e.scheduler.get('spec')
    b=replace(a,processed=7)
    spec=a.sampler.speculation
    assert proposal_widths(e.scheduler,[b,a,a],[spec,spec,None],3)==[0,3,0]
    assert proposal_widths(e.scheduler,[a,a],[spec,spec],2)==[1,1]
    assert proposal_widths(e.scheduler,[a],[spec],0)==[0]


def test_lookup_does_not_consume_target_kv_delta():
    from ember.distributed.engine import DistributedEngine
    from ember.cache.kv_residency import KVResidencyTracker
    e=object.__new__(DistributedEngine)
    e.config=SimpleNamespace(timeout=1)
    e.scheduler=SimpleNamespace(has_work=True,decode_lookahead_groups=lambda:())
    e._kv_residency=KVResidencyTracker(4)
    e._kv_residency.retain(8)
    e._pending_decode=None
    sent=[[],[],[],[]]
    e._connections=[SimpleNamespace(send=box.append) for box in sent]
    e._receive_all=lambda _: [{}]*4
    e._rpc('draft_lookup',histories=[(1,1)],widths=[1])
    e._rpc('sample_batch',chunks=())
    for first,second in sent:
        assert 'kv_residency' not in first
        assert tuple(second['kv_residency']['commit'])==(2,)
