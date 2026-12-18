from dataclasses import replace
import pytest

from ember.distributed.config import ParallelConfig
from ember.execution.planning import GroupPlan, _digest
from ember.execution.startup import StartupArtifacts, StartupPlan
from tests.test_execution_manifest import ep


def test_replica_uses_storage_callback_without_tp_packing(monkeypatch):
    for key in ('NONFUSED_INIT_PLAN', 'WEIGHT_TRANSFER_OVERLAP', 'EARLY_MODEL_META', 'WEIGHT_ON_STORAGE'):
        monkeypatch.setenv('EMBER_' + key, '1')
    monkeypatch.setenv('EMBER_WEIGHT_TRANSFER_LIBRARY', 'native.so')
    c = ParallelConfig('model', world_size=1, mode='load', archive='/a', decode_fastpath=True,
                       overlap_weight_loading=True)
    plan = StartupPlan.bind(c, StartupArtifacts.resolve(c), early_cuda=True)
    assert plan.transfer and plan.early_meta and plan.on_storage and plan.native_library
    with pytest.raises(ValueError, match='early CUDA'):
        StartupPlan.bind(c, plan.artifacts, early_cuda=False)


def test_host_preparation_is_independent_of_replication(monkeypatch):
    monkeypatch.setenv('EMBER_EARLY_MODEL_META', '1')
    monkeypatch.setenv('EMBER_NONFUSED_INIT_PLAN', '1')
    monkeypatch.setenv('EMBER_DP_STARTUP_OVERLAP', '0')
    monkeypatch.delenv('EMBER_STARTUP_OVERLAP', raising=False)
    monkeypatch.delenv('EMBER_COMM_OVERLAP', raising=False)
    monkeypatch.delenv('EMBER_TP_EARLY_BACKEND', raising=False)
    c, _ = ep()
    c = replace(c, mode='load', archive='/a', overlap_weight_loading=True)
    artifacts = StartupArtifacts(False, False, False, True, True)
    plan = StartupPlan.bind(c, artifacts, early_cuda=True)
    assert plan.preload_host and not plan.overlap_comm
    tp = ParallelConfig('model', world_size=4, mode='load', archive='/a', decode_fastpath=True,
                        decode_reduce_norm=True, overlap_weight_loading=True, prefill_graphs=True,
                        operator_resources=True, prefill_decode_overlap=True, worker_prepare_overlap=True,
                        prefill_chunk_size=128, prefill_qkv_fusion=True)
    dense = StartupArtifacts(True, True, True, False, True)
    plan = StartupPlan.bind(tp, dense, early_cuda=True)
    assert plan.preload_host and plan.overlap_comm and plan.early_backend
    assert not plan.prime_prefill
    monkeypatch.setenv('EMBER_TP_EARLY_BACKEND', '0')
    plan = StartupPlan.bind(tp, dense, early_cuda=True)
    assert plan.overlap_comm and not plan.early_backend
    monkeypatch.delenv('EMBER_TP_EARLY_BACKEND')
    monkeypatch.setenv('EMBER_COMM_OVERLAP', '0')
    plan = StartupPlan.bind(tp, dense, early_cuda=True)
    assert plan.preload_host and not plan.overlap_comm
    monkeypatch.setenv('EMBER_STARTUP_OVERLAP', '0')
    plan = StartupPlan.bind(c, artifacts, early_cuda=True)
    assert not plan.preload_host and not plan.overlap_comm
    monkeypatch.setenv('EMBER_STARTUP_OVERLAP', '1')
    plan = StartupPlan.bind(replace(c, mode='save'), artifacts, early_cuda=False)
    assert not plan.preload_host and not plan.overlap_comm
    plan = StartupPlan.bind(c, replace(artifacts, moe_aot=False), early_cuda=True)
    assert not plan.preload_host


def test_tp2_indexed_prefill_and_legacy_identity(monkeypatch):
    from ember.execution.execution_backend import initialization_contract
    from ember.execution.startup import startup_overlap

    monkeypatch.delenv('EMBER_TP_PRIME', raising=False)
    legacy = ParallelConfig('model', world_size=2, mode='load', archive='/a',
                            decode_fastpath=True, operator_resources=True,
                            prefill_chunk_size=128, prefill_qkv_fusion=True)
    for key in ('NONFUSED_INIT_PLAN', 'EARLY_MODEL_META', 'WEIGHT_ON_STORAGE',
                'WEIGHT_TRANSFER_OVERLAP', 'PREFILL_INIT_PLAN', 'PREFILL_AOT',
                'FLASHINFER_AOT', 'WEIGHT_INDEX'):
        monkeypatch.setenv('EMBER_' + key, '1')
    monkeypatch.setenv('EMBER_WEIGHT_TRANSFER_LIBRARY', '/native.so')
    monkeypatch.delenv('EMBER_STARTUP_OVERLAP', raising=False)
    monkeypatch.delenv('EMBER_TP_EARLY_BACKEND', raising=False)
    assert not legacy.uses_init_plan and not startup_overlap(legacy)
    assert 'restore_protocol' not in legacy.compatibility()
    c = replace(legacy, mode='save', overlap_weight_loading=True, prefill_graphs=True,
                prefill_decode_overlap=True, worker_prepare_overlap=True)
    budgeted = replace(c, max_batch=64, elastic_kv=True, device_memory_budget_mib=44032,
                       coalesce_prefill=True, coalesce_requests=16, batch_token_budget=2048,
                       prefill_token_relay=True, mixed_forward=True)
    assert not c.schedule.graph_policy
    assert budgeted.schedule.graph_policy == 'pack'
    assert budgeted.schedule.kv_leaf_candidates and budgeted.schedule.mixed_fa2
    assert budgeted.compatibility() == replace(budgeted, optimize_turnover=False).compatibility()
    group = GroupPlan.resolve(c, 'qwen3')
    group.startup.validate(c)
    assert group.communication.algorithm == 'two_shot'
    assert group.startup.prefill_init and group.startup.flashinfer_aot
    assert initialization_contract(c).revision == 2
    ranks = [dict(rank=i, stages=dict(weight_index=dict(sha256=str(i))), attention_profile='dedicated')
             for i in (1, 0)]
    identity = dict(configuration=c.compatibility(), model=dict(model_type='qwen3'))
    record = dict(execution_plan=group.archive(identity, 'dedicated', ranks), ranks=ranks)
    load = replace(c, mode='load')
    assert load.compatibility() == c.compatibility()
    monkeypatch.delenv('EMBER_WEIGHT_INDEX')
    bound, _ = GroupPlan.restore(load, identity, record)
    assert bound.weight_indices == ('0', '1')
    plan = StartupPlan.bind(load, bound.startup, early_cuda=True)
    assert plan.read_files and plan.transfer and plan.early_backend and plan.on_storage
    assert plan.prime_prefill
    monkeypatch.setenv('EMBER_TP_PRIME', '0')
    assert not StartupPlan.bind(load, bound.startup, early_cuda=True).prime_prefill
    assert not plan.overlap_comm
    with pytest.raises(ValueError, match='TP4'):
        replace(c, decode_reduce_norm=True)


@pytest.mark.parametrize('storage',['bfloat16','float8_e4m3fn'])
def test_prefill_prime_keeps_model_and_live_cache_private(storage):
    from types import SimpleNamespace as Obj
    from unittest.mock import Mock
    import torch
    from ember.execution.prefill_prime import prime_prefill

    # Use strided sentinel KV and an embedding with no weight. A real
    # parameter read would be invalid while the transfer is still running.
    kv = torch.full((4, 2, 1, 8), 7., dtype=torch.bfloat16).to(getattr(torch,storage)).transpose(0, 1)
    call = Mock()
    attn = Obj(num_heads=2, num_kv_heads=1, head_dim=8, q_norm=Obj(eps=1e-6),
               rope_theta=10000., prefill_qkv_prepare=call)
    model = Obj(model=Obj(layers=[Obj(self_attn=attn)], embed_tokens=Obj(start=64)),
                config=Obj(hidden_size=16), lm_head=Obj(collective=Obj(rank=1, world_size=2),
                                                     out_features=64, vocab_size=100))
    workspace = torch.empty(8192, dtype=torch.uint8)
    prime_prefill(model, Obj(key=kv, value=kv, compute_dtype=torch.bfloat16), None, workspace)
    call.assert_called_once()
    assert call.call_args.args[0].shape == (1, 32)
    assert call.call_args.args[0].dtype == torch.bfloat16
    for view in call.call_args.args[5:7]:
        assert view.dtype == kv.dtype and view.stride() == kv[0].stride()
        assert view.untyped_storage().data_ptr() != kv.untyped_storage().data_ptr()
    assert torch.all(kv.float() == 7)


def test_restore_v2_does_not_require_index():
    c, identity = ep()
    plan = GroupPlan.resolve(c, 'qwen3_moe')
    payload = plan.archive(identity, 'dedicated')['payload']
    del payload['group']['startup'], payload['group']['weight_indices']
    payload['version'] = 2
    record = dict(execution_plan=dict(payload=payload, sha256=_digest(identity, payload)),
                  ranks=[dict(attention_profile='dedicated') for _ in range(4)])
    assert GroupPlan.restore(c, identity, record)[0] == plan


def test_startup_artifacts_recovered_by_rank(monkeypatch):
    c, _ = ep()
    monkeypatch.setenv('EMBER_NONFUSED_INIT_PLAN', '1')
    c = replace(c, mode='save', archive='/a', overlap_weight_loading=True)
    identity = dict(configuration=c.compatibility(), model=dict(model_type='qwen3_moe'))
    for key in ('WEIGHT_INDEX', 'MOE_AOT', 'PREFILL_INIT_PLAN'):
        monkeypatch.setenv('EMBER_' + key, '1')
    group = GroupPlan.resolve(c, 'qwen3_moe')
    group.startup.validate(c)
    ranks = [dict(rank=i, stages=dict(weight_index=dict(sha256=str(i))), attention_profile='dedicated')
             for i in reversed(range(4))]
    record = dict(execution_plan=group.archive(identity, 'dedicated', ranks), ranks=ranks)
    monkeypatch.delenv('EMBER_WEIGHT_INDEX')
    monkeypatch.delenv('EMBER_MOE_AOT')
    bound, _ = GroupPlan.restore(replace(c, mode='load'), identity, record)
    assert bound.startup.moe_aot and not bound.startup.prefill_init
    assert bound.weight_indices == ('0', '1', '2', '3')
