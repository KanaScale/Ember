import pytest

from ember.cache.kv_residency import KVResidencyPlan
from ember.distributed.config import ParallelConfig
from experiments.joint_decode import capacities, search, simulate


def test_thresholds_and_window():
    config = ParallelConfig('cpu',max_batch=4,max_context=16,block_size=4,num_blocks=17,
                            prefill_chunk_size=16)
    plan = KVResidencyPlan(1,17,2*2**20,2*2**20)
    work = dict(requests=8,concurrency=4,lengths=[[4,9]])
    assert capacities(config,plan,work,3)==[1,2,3]
    with pytest.raises(ValueError,match='single request shape'):
        capacities(config,plan,dict(work,lengths=[[4,9],[2,8]]),3)
    trace = simulate((config,plan,work,1))
    assert trace['batch']['tokens']==72 and trace['steady']['tokens']==36
    assert trace['batch']['prefill']==32
    assert trace['batch']['histogram']=={2:32}
    assert trace['steady']['histogram']=={2:16}
    assert trace['steady']['prefill']==16
    # Two pending clients wait through each of the first three eight-step
    # decode waves. The replacement clients have not been submitted yet.
    assert trace['waiting']['histogram']=={2:48}
    assert trace['waiting']['prefill']==(4+4+4+2)*8
    assert trace['drain']['histogram']=={2:8}
    assert trace['drain']['prefill']==0
    two = simulate((config,plan,dict(work,concurrency=2),1))
    assert not two['waiting']['histogram'] and two['waiting']['prefill']==64


def trace(groups,n,steps,prefill=0):
    stats = dict(tokens=60,histogram={n:steps},context=0,prefill=prefill)
    return dict(kv_groups=groups,steady=stats,batch=stats)


def test_trade_group_for_graph_and_include_mandatory_rows():
    cost = dict(gemm_ms={4:5,6:6,8:12},fixed_ms=0,kv_ms_per_token=0,prefill_ms_per_token=1)
    base = dict(kv_groups=3,decode_buckets=[1,2,4,8])
    def pick(available,pre=0):
        return search([trace(1,4,15),trace(2,5,12,pre),trace(3,6,10)],8,
                      [6],cost,available,10,4,base)
    # At 30 bytes B6 fits with two groups, while the larger cap must use B8.
    result = pick(30)
    assert result['winner']['kv_groups']==2
    assert result['winner']['decode_buckets']==[1,2,4,6,8]
    assert result['winner']['steady']['ms']==72
    assert result['reference']['steady']['ms']==120
    assert pick(34)['winner']['kv_groups']==3
    assert pick(30,4)['winner']['kv_groups']==1
    assert all(r['headroom_bytes']>=0 for r in result['candidates'])


def test_steady_precedes_batch_and_layout_breaks_ties():
    cost = dict(gemm_ms={4:4,6:6,8:8},fixed_ms=1,kv_ms_per_token=0,prefill_ms_per_token=1)
    ref = dict(kv_groups=2,decode_buckets=[1,2,4,8])
    a,b = trace(1,4,15),trace(2,6,10)
    b['batch'] = dict(b['batch'],prefill=100)
    winner = search([a,b],8,[6],cost,24,10,4,ref)['winner']
    assert winner['kv_groups']==2 and winner['steady']['ms']==70
    assert winner['batch']['ms']==170
    with pytest.raises(ValueError,match='no feasible'):
        search([a],8,[6],cost,9,10,4,ref)


def test_ttft_includes_waiting_for_an_earlier_decode_and_limits_layout():
    cost = dict(gemm_ms={6:6,8:9},fixed_ms=1,kv_ms_per_token=0,prefill_ms_per_token=1)
    ref = dict(kv_groups=2,decode_buckets=[1,2,4,8])
    t = trace(2,6,10)
    t.update(requests=2,waiting=dict(histogram={6:1},prefill=2,context=0),
             drain=dict(histogram={6:3},prefill=0,context=0))
    def plan(limit):
        return search([t],8,[6],cost,24,10,4,ref,mean_ttft_ms=limit)
    p = plan('4.5')
    assert p['feasible_count']==1 and p['winner']['mean_ttft_ms']==4.5
    assert p['winner']['drain_ms']==21 and p['winner']['batch']['ms']==70
    assert not p['reference']['feasible']
    assert plan('auto')['mean_ttft_limit_ms']==6
    with pytest.raises(ValueError,match='no layout'):
        plan(4)
    for bad in (0,float('inf'),float('nan')):
        with pytest.raises(ValueError,match='positive'):
            plan(bad)


def test_full_batch_can_outweigh_steady_when_ttft_allows_both():
    cost = dict(gemm_ms={4:4,8:8},fixed_ms=0,kv_ms_per_token=0,prefill_ms_per_token=1)
    ref = dict(kv_groups=2,decode_buckets=[1,2,4,8])
    a,b = trace(1,4,15),trace(2,6,10)
    for t,tail in ((a,10),(b,1)):
        t.update(requests=1,waiting=dict(context=0,histogram={},prefill=1),
                 drain=dict(context=0,histogram={4:tail},prefill=0))
        hist = t['batch']['histogram'].copy()
        hist[4] = hist.get(4,0)+tail
        t['batch'] = dict(t['batch'],prefill=1,histogram=hist)
    p = search([a,b],8,[],cost,20,10,4,ref,mean_ttft_ms='auto')
    assert p['unconstrained']['kv_groups']==1
    assert p['winner']['kv_groups']==2 and p['winner']['batch']['ms']==85
