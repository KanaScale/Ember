from types import SimpleNamespace

import pytest

from ember.cache.kv_residency import KVResidencyPlan
from ember.distributed.config import ParallelConfig
from experiments.decode_forecast import forecast, schedule, MIB
from experiments.gemm_probe import projections


def test_concurrency_tail_and_length_mix():
    cfg = ParallelConfig('cpu',max_batch=4,max_context=64,block_size=4,num_blocks=65,
                         prefill_chunk_size=16)
    plan = KVResidencyPlan(1,65,4096,2*MIB)
    workload = dict(requests=5,concurrency=2,lengths=[[4,6]])
    hist,mixed = schedule(cfg,plan,1,workload)
    assert hist=={2:10,1:5} and not mixed
    workload.update(lengths=[[4,3],[7,8]])
    hist,mixed = schedule(cfg,plan,1,workload)
    assert max(hist)<=2 and sum(n*c for n,c in hist.items())+mixed==3*2+2*7
    with pytest.raises(ValueError,match='lengths'):
        schedule(cfg,plan,1,dict(workload,lengths=[[64,2]]))


def test_page_boundary_and_cow_reserve():
    cfg = ParallelConfig('cpu',max_batch=4,max_context=16,block_size=4,num_blocks=17,
                         prefill_chunk_size=16)
    # One slab holds eight pages, less one dummy and one transient page.
    plan = KVResidencyPlan(1,17,2*MIB,2*MIB)
    work = dict(requests=4,concurrency=4,lengths=[[4,9]])
    assert max(schedule(cfg,plan,1,work)[0])==2
    assert max(schedule(cfg,plan,1,dict(work,lengths=[[4,10]]))[0])==1


def test_budget_from_geometry_without_history():
    local = SimpleNamespace(hidden_size=5120,head_dim=128,num_hidden_layers=64,
                            num_key_value_heads=2,num_attention_heads=16,intermediate_size=6400,
                            qk_norm=True,vocab_size=151936,tie_word_embeddings=False)
    cfg = ParallelConfig('cpu',world_size=4,max_batch=64,max_context=4096,block_size=16,
                         num_blocks=4097,prefill_chunk_size=128,elastic_kv=True,decode_fastpath=True,
                         device_memory_budget_mib=24576,mode='save',archive='test')
    work = dict(requests=2,concurrency=2,lengths=[[16,4]],runtime_reserve_mib=2048)
    p,hist = forecast(cfg,local,projections(local),work,24836,2*MIB)
    assert p['blocks_per_group']==32 and p['group_bytes']==32*MIB
    assert p['kv_groups']*p['group_bytes']+p['available_bytes']+p['weight_bytes']+2048*MIB==24836*MIB
    assert p['graph_allowance_bytes']<=p['available_bytes']<p['graph_allowance_bytes']+32*MIB
    assert hist=={2:3}
    with pytest.raises(ValueError,match='insufficient'):
        forecast(cfg,local,projections(local),work,100,2*MIB)
