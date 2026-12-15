from itertools import product
from dataclasses import replace

import pytest

from ember.cache.kv_residency import KVResidencyTracker
from ember.scheduling.scheduler import Scheduler
from tests.test_mixed_prefill_budget import config

from ember.scheduling.scheduler import Request
from ember.scheduling.lifetime import crosses_boundary, decode_boundaries, lifetime_fits as fits
from ember.execution.decode_buckets import DecodeBuckets


def request(prompt,output,generated):
    r = Request('test',(1,)*prompt,output)
    if generated:
        r.generated = [1]*generated
        r.processed = prompt+generated-1
    return r


def test_release_must_wait_for_successor_and_leave_copy_room():
    old = request(4,6,5)
    new = request(4,6,0)
    # At t=1 the old request reaches 9 tokens. Its three pages are still
    # held at t=2, when the new prompt can already occupy two pages.
    assert not fits([old],new,4,5)
    assert fits([old],new,4,6)
    assert not fits([request(4,6,0)],new,4,6)
    assert not fits([old],request(4,6,1),4,6)


def test_peak_at_retirements_matches_every_step_with_page_rounding():
    # Compare the event-only test against an explicit replay in which each
    # decoder holds its final KV for one additional dispatch.
    for block,a,b in product((1,2,4,8),range(8),range(8)):
        active = [request(5,7,a),request(3,7,b)]
        new = request(6,9,0)
        def pages(r,t):
            n = len(r.generated)
            if n and t>r.max_new_tokens-n+1:
                return 0
            growth = min(r.max_new_tokens-1,n+t-1)
            return (len(r.prompt_tokens)+growth+block-1)//block
        copies = 1+sum(not r.generated or (len(r.generated)==1 and r.processed%block!=0)
                       for r in active)
        peak = max(copies+sum(pages(r,t) for r in [*active,new]) for t in range(1,10))
        assert fits(active,new,block,peak)
        assert not fits(active,new,block,peak-1)


def test_runtime_only_and_requires_decode_progress():
    cfg = replace(config(),attention='flashinfer',elastic_kv=True,device_memory_budget_mib=24576,
                  prefill_token_relay=True,mixed_forward=True,batch_token_budget=512)
    enabled = replace(cfg,lifetime_admission=True)
    assert enabled.compatibility()==cfg.compatibility()
    assert replace(enabled,guard_decode_cost=True).compatibility()==cfg.compatibility()
    with pytest.raises(ValueError,match='guard_decode_cost'):
        replace(cfg,guard_decode_cost=True)
    with pytest.raises(ValueError,match='lifetime'):
        replace(enabled,device_memory_budget_mib=0)
    with pytest.raises(ValueError,match='lifetime'):
        replace(enabled,batch_token_budget=0)


@pytest.mark.parametrize('enabled',[False,True])
def test_partial_prefix_with_relay_and_release(enabled):
    s = Scheduler(max_batch=2,max_context=24,block_size=4,num_blocks=32,paged_context=True)
    s.configure_budget(KVResidencyTracker(8),1,lifetime=enabled)
    s.submit(Request('a',(1,2,3,4),10))
    opts = dict(token_budget=8,chunk_size=4,batch_token_budget=8)
    pre = s.plan_iteration(**opts)
    s.complete_chunk(pre.prefills[0],7)
    for i in range(8):
        s.complete(s.plan_iteration(**opts).decode,{'a':7})
    s.submit(Request('b',(1,2,8,9),10))
    it = s.plan_iteration(**opts)
    assert bool(it.prefills)==enabled
    assert s.lifetime_admissions==int(enabled)
    if enabled:
        assert it.copies and it.prefills[0].start==2
        s.complete_copies(it.copies)
        old = s.submit_decode(it.decode,0)
        pending = s.submit_prefill(it.prefills,0,offset=1)
        successor = s.plan_iteration(**opts)
        assert [t.request_id for t in successor.decode.tasks]==['b']
        s.resolve_decode(old,{'a':7})
        s.resolve_decode(pending,{'b':7})
        s.complete(successor.decode,{'b':7})
        while s.has_work:
            s.complete(s.plan_iteration(**opts).decode,{'b':7})
        assert s.preemptions==0


def test_cost_boundaries_follow_local_bucket_and_rank_layout():
    table = DecodeBuckets.resolve(64,[1,2,4,8,16,24,32,40,64]).lookup
    guards = decode_boundaries(table,[{40:80},{40:78}])
    assert guards[40]==() and guards[39]==((78,2),) and 38 not in guards
    long = request(2048,1024,2)
    short = request(16,8,1)
    assert crosses_boundary(guards[39],[long]*39,short,16)
    assert not crosses_boundary(guards[39],[long]*37+[short]*2,long,16)
    assert crosses_boundary(guards[40],[short]*40,short,16)
    assert 39 not in decode_boundaries(table,[{}])
    assert 36 in decode_boundaries(table,[{40:72}])


def test_guard_blocks_only_optional_early_admissions():
    s=Scheduler(max_batch=2,max_context=20,block_size=4,num_blocks=21)
    s.configure_budget(KVResidencyTracker(8),1,lifetime=True)
    s.decode_boundaries={1:()}
    s._active['a']=request(4,10,9)
    assert s._admission_fits(request(4,2,0),0,())
    assert not s._admission_fits(request(4,10,0),0,())
    assert s.cost_deferrals==1
    s.decode_boundaries={}
    assert s._admission_fits(request(4,10,0),0,())
