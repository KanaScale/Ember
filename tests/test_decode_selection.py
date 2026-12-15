import json

import pytest

from ember.execution.decode_buckets import DecodeBuckets
from experiments.plan_decode_buckets import plan, replay_histogram, select
from experiments import gemm_buckets as gemm


def test_filter_mixed_and_maximize_live_rows():
    old = DecodeBuckets.powers(64)
    hist = replay_histogram({20:9, 31:1, 33:80, 36:12, 64:1}, {32:9, 64:13}, old)
    assert hist == {20:8, 31:1, 36:12, 64:1}
    with pytest.raises(ValueError):
        replay_histogram({20:2}, {32:3}, old)


@pytest.mark.parametrize('space,expected', [(0,[]), (3,[]), (4,[36]), (8,[36,20]), (40,[36,20])])
def test_rank_by_marginal_savings(space, expected):
    hist = {20:1000, 36:3000, 12:4, 28:4}
    result = select(64, hist, available_bytes=space, cost_bytes=4)
    assert [p['bucket'] for p in result['picks']] == expected
    target = DecodeBuckets.resolve(64, result['decode_buckets'])
    assert result['original_rows']-result['saved_rows'] == sum(target.lookup[n]*c for n,c in hist.items())


def test_adjacent_choices_do_not_double_count():
    result = select(64, {36:100,40:100}, available_bytes=12, cost_bytes=4)
    assert result['picks'] == [dict(bucket=40,saved_rows=4800),dict(bucket=36,saved_rows=400)]
    assert not select(64, {32:500}, available_bytes=100, cost_bytes=1)['picks']
    assert not select(64, {}, available_bytes=0, cost_bytes=1)['picks']


def test_keep_kv_on_tightest_rank(tmp_path):
    path = tmp_path/'final.json'
    cfg = dict(max_batch=64,world_size=2)
    r = dict(graph_replay_buckets={'64':100,'32':50})
    budget = dict(device_budget_bytes=1024<<20,rank_non_kv_bytes=[400<<20,508<<20],
                  kv_budget_bytes=512<<20,kv_group_limit=16)
    data = dict(memory_budget=budget,planned_batch_sizes={'53':100,'22':50},rank_final=[r,r],
                rank_startup=[dict(compatibility=dict(configuration=cfg))]*2)
    path.write_text(json.dumps(dict(execution=data)))
    assert plan(path,cost_mib=4)['decode_buckets'] == [1,2,4,8,16,32,56,64]
    with pytest.raises(ValueError):
        plan(path,cost_mib=4,budget_mib=1019)
    cfg['ep_attention_dp'] = True
    path.write_text(json.dumps(dict(execution=data)))
    with pytest.raises(ValueError, match='local row'):
        plan(path,cost_mib=4)


def test_repeated_gemm_boundaries_exclude_head_and_minor_changes():
    def counts(names):
        launches = names*2+['head','act','act']
        return gemm.projection_counts([dict(params=dict(function_name='nvjet_'+s if s!='act' else s))
                                       for s in launches])
    assert gemm.transitions({12:counts(list('abcd')),16:counts(list('abce')),
                             20:counts(list('abxy'))})=={12:.25,16:.5}
    with pytest.raises(ValueError,match='nvjet'):
        gemm.projection_counts([])


@pytest.mark.parametrize('space,extra', [(0,[]),(4,[40]),(8,[24,40]),(12,[24,40])])
def test_weighted_time_and_memory(space,extra):
    # A smaller graph need not be faster. The tail cannot displace a busy main batch.
    times={(20,24):10,(20,32):10.5,(36,40):12,(36,48):13,(36,64):14}
    result=gemm.choose(64,{20:1000,36:3000},[24,40,48],times,available_bytes=space,cost_bytes=4)
    assert result['decode_buckets']==sorted([1,2,4,8,16,32,64]+extra)
    assert result['estimated_extra_bytes']<=space


def test_ceiling_routing_matches_exhaustive_search():
    from itertools import combinations
    hot={33:25,39:250,43:13,46:8}
    options=[36,40,44,48]
    times={(n,b):1+(n*b%13)/100 for n in hot for b in options+[64] if n<=b}
    picked=gemm.choose(64,hot,options,times,available_bytes=3,cost_bytes=1,tolerance=0)
    for point in picked['frontier']:
        def cost(combo):
            return sum(c*times[n,min(b for b in (*combo,64) if b>=n)] for n,c in hot.items())
        assert point['weighted_ms']==pytest.approx(min(map(cost,combinations(options,point['extra']))))


def test_tolerance_and_bad_samples():
    spec=dict(profile=dict(world_size=1,max_batch=8,source_buckets=[1,2,4,6,8],available_bytes=10),
              pairs=[(5,6),(5,8)],boundaries=[6],hot={'5':10},cost_bytes=1)
    samples=[dict(live=5,bucket=b,ms=[t]*8,output=[7]*5) for b,t in [(6,10),(8,10.02)]]
    events=dict(ranks=[dict(rank=0,samples=samples)],expected=7,length=128)
    assert gemm.select(spec,events)['extra_graphs']==0
    assert gemm.select(spec,events,tolerance=0)['extra_graphs']==1
    samples[0]['output'][0]=6
    with pytest.raises(ValueError,match='measurement'):
        gemm.select(spec,events)


def test_direct_uses_local_shapes_and_worst_rank_without_archive():
    from types import SimpleNamespace
    from experiments.gemm_probe import projections, select as direct
    local=SimpleNamespace(hidden_size=5120,intermediate_size=6400,num_attention_heads=16,
                          num_key_value_heads=2,head_dim=128)
    assert projections(local)==((5120,2560),(2048,5120),(5120,12800),(6400,5120))
    profile=dict(world_size=2,max_batch=16,replay_steps=100,available_bytes=4<<20)
    def rank(change):
        return {b:dict(kernels=['nvjet_a']*(4 if b<=12 else 4-change)+['nvjet_b']*(change if b>12 else 0),
                       ms=[2 if b>12 else 1]*8) for b in (1,2,4,8,12,16)}
    ranks=[rank(1),rank(2)]
    assert direct(profile,{10:100},ranks)['decode_buckets']==[1,2,4,8,12,16]
    ranks[0][12]['ms']=[3]*8
    assert direct(profile,{10:100},ranks)['extra_graphs']==0
    with pytest.raises(ValueError,match='incomplete'):
        direct(profile,{10:100},ranks[:1])
    ranks[1][12]['ms'][1]=float('nan')
    with pytest.raises(ValueError,match='invalid'):
        direct(profile,{10:100},ranks)
