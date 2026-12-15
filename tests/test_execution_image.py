"""CPU checks for the data-only rank image and its relocation boundaries."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import json

import pytest
import torch

from ember.execution.image import ExecutionImage, FILE, FORMAT
from ember.execution.planning import GroupPlan
from ember.graphs.persistence import RankArchive
from ember.resources.resource_plan import ResourcePlan
from ember.resources.workspace_plan import attention_workspace_plan
from ember.weights.weight_layout import WeightLayout
from tests.test_native_load import pair
from tests.test_resource_schema import scope
from tests.test_weight_layout import AlignedCPUProvider


@pytest.mark.parametrize('tied', (False, True))
def test_no_parameter_construction(tied, monkeypatch):
    model = pair(tied)
    layout = WeightLayout(model, scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    with monkeypatch.context() as m:
        m.setattr(torch.nn.Parameter, '__new__', lambda *a, **k: pytest.fail('parameter construction'))
        views = layout.tensors()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        view = views[name]
        assert type(view) is torch.Tensor and view.dtype == parameter.dtype
        assert view.data_ptr() == parameter.data_ptr() and view.shape == parameter.shape
    assert (views['left.weight'].data_ptr() == views['right.weight'].data_ptr()) == tied
    layout.close()


def test_resource_round_trip():
    plan = attention_workspace_plan((1, 2, 4), prefill=True, strategy='all-shared')
    saved = json.loads(json.dumps(plan.description()))
    assert ResourcePlan.from_image(saved) == plan
    with pytest.raises(ValueError, match='schema'):
        ResourcePlan.from_image(dict(saved, plan_version=7))


def test_rank_image_digest_and_order(tmp_path):
    from ember.distributed.config import ParallelConfig
    c = ParallelConfig('unused', world_size=2, decode_fastpath=True)
    plan = GroupPlan.resolve(c, 'qwen3')
    plan = replace(plan, startup=replace(plan.startup, weight_index=True))
    ranks = [dict(rank=i, stages=dict(weight_index=dict(sha256=str(i), transfer=dict(sha256='t')),
                                      execution_image=dict(sha256='image'+str(i)))) for i in (1, 0)]
    archive = plan.archive({}, 'tc', ranks)
    assert archive['payload']['group']['images'] == ['image0', 'image1']
    del ranks[0]['stages']['execution_image']
    with pytest.raises(ValueError, match='incomplete'):
        plan.archive({}, 'tc', ranks)
    data = dict(format=FORMAT, model=dict(num_hidden_layers=1), rank=0, width=2, blocks=[{}],
                communication=vars(plan.communication), index='0', transfer='t', manifest='wrong')
    (tmp_path/'ember.json').write_text('{}')
    path = tmp_path/FILE
    path.write_text(json.dumps(data))
    plan = replace(plan, weight_indices=('0','1'), weight_transfers=('t','t'),
                   images=(sha256(path.read_bytes()).hexdigest(),)*2)
    with pytest.raises(ValueError, match='group plan'):
        ExecutionImage(RankArchive(tmp_path), plan, 1)
    with pytest.raises(ValueError, match='rank archive checksum'):
        ExecutionImage(RankArchive(tmp_path), plan, 0)
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='image checksum'):
        ExecutionImage(RankArchive(tmp_path), plan, 0)


def test_lower_and_bind_private_stream_without_modules(tmp_path, monkeypatch):
    from ember.cache.capacity_plan import KVCapacityPlan
    from ember.distributed.config import ParallelConfig
    from ember.execution.image import compile_image
    from ember.execution.image_ops import BoundImage
    from ember.models.dense_tp import build_tp_model
    from ember.models.prefill_prepare import prepare_prefill
    from ember.models.qwen3 import Qwen3Config
    from ember.resources.activation_arena import ActivationArena

    group = GroupPlan.resolve(ParallelConfig('unused', world_size=2, decode_fastpath=True), 'qwen3')
    group = replace(group, communication=replace(group.communication, rows=4))
    collective = SimpleNamespace(world_size=2, rank=1)
    config = Qwen3Config(256, 256, 512, 2, 2, 2, 128, 1e-6, 10000., False, False)
    with torch.device('meta'):
        source = build_tp_model(config, collective, fused_kernels=True, decode_fastpath=True).bfloat16()
    for layer in source.model.layers:
        layer.self_attn.inv_freq = None
        layer.self_attn.prefill_qkv_prepare = layer.self_attn.decode_qkv_prepare = prepare_prefill
    source.prepared_norm = object()
    root = WeightLayout(source, scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    arena = ActivationArena(source, 4, scope(), operator_resources=True)
    contracts = dict(activation_arena=arena.description(), decode_attention=dict(use_tensor_cores=True),
                     prefill_qkv_prepare=dict(version=1))
    capacity = KVCapacityPlan(4, 4, 1024, 4, 0, 0, 'test', False)
    record = dict(format_version=2, runtime_identity={}, execution_resources=dict(contracts=contracts),
                  resource_plan=attention_workspace_plan((1,2)).description(),
                  compatibility=dict(kv_capacity=capacity.description()))
    (tmp_path/'ember.json').write_text(json.dumps(record))
    index = dict(sha256='index', transfer=dict(sha256='tx'))
    info = compile_image(tmp_path, source, arena, group, index, 1)
    group = replace(group, weight_indices=('', 'index'), weight_transfers=('', 'tx'), images=('', info['sha256']))
    monkeypatch.setattr('ember.graphs.persistence.foundry_runtime_identity', lambda: {})
    image = ExecutionImage(RankArchive(tmp_path), group, 1)
    assert image.kv_capacity == capacity and image.activation_plan == arena.plan
    monkeypatch.setattr('ember.models.prepared_norm.PreparedNorm', lambda *a, **k: object())
    monkeypatch.setattr(torch.nn.Module, '__init__', lambda *a, **k: pytest.fail('module built on LOAD'))
    bound = BoundImage(image, root).bind(collective, arena.tensors)
    other = SimpleNamespace(collective=SimpleNamespace(world_size=2, rank=1),
                            tensors={k: torch.empty_like(v) for k,v in arena.tensors.items()})
    prefill = bound.private_prefill(other)
    assert bound.report()['parameters'] == 0
    assert prefill.first_norm is bound.first_norm and prefill.weights is bound.weights
    assert prefill.model.embed_tokens.start == source.model.embed_tokens.start
    assert prefill.model.collective is other.collective and bound.model.collective is collective
    for i, layer in enumerate(source.model.layers):
        assert prefill.model.blocks[i][1].data_ptr() == layer.self_attn.qkv_proj.weight.data_ptr()
        assert bound.model.blocks[i][-1] is layer.mlp.output_buffer
        assert prefill.model.blocks[i][-1] is other.tensors[f'activation.{i}.activated']
    arena.close()
    root.close()


def test_image_preloads_host_without_meta_model(monkeypatch):
    from ember.distributed.config import ParallelConfig
    from ember.execution.startup import StartupPlan, StartupArtifacts

    cfg = ParallelConfig('unused', world_size=4, decode_fastpath=True, mode='load',
                         archive='unused', overlap_weight_loading=True, prefill_graphs=True,
                         operator_resources=True, prefill_decode_overlap=True, worker_prepare_overlap=True,
                         prefill_chunk_size=128, prefill_qkv_fusion=True)
    for key in ('NONFUSED_INIT_PLAN', 'EARLY_MODEL_META', 'WEIGHT_TRANSFER_OVERLAP', 'WEIGHT_ON_STORAGE'):
        monkeypatch.setenv('EMBER_' + key, '1')
    monkeypatch.setenv('EMBER_WEIGHT_TRANSFER_LIBRARY', 'library')
    a = StartupArtifacts(True, True, True, False, True)
    plan = StartupPlan.bind(cfg, a, early_cuda=True, image=True)
    assert not plan.early_meta and plan.read_files and plan.preload_host
