from dataclasses import replace
import json

import pytest
import torch
from safetensors.torch import save_file

from ember.models.dense_tp import RowParallelLinear, build_tp_model, checkpoint_shards
from ember.models.expert_parallel import ExpertParallelMLP
from ember.models.qwen3_moe import Qwen3MoeConfig
from ember.models.adapter import validate_model_execution
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from ember.scheduling.scheduler import StepPlan, TokenTask


class LocalCollective:
    world_size = 2

    def __init__(self, rank):
        self.rank = rank

    def all_reduce(self, value):
        return value


def config(**updates):
    raw = dict(model_type='qwen3_moe', vocab_size=32, hidden_size=8,
               intermediate_size=16, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=2,
               num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6,
               norm_topk_prob=True, decoder_sparse_step=2)
    raw.update(updates)
    return Qwen3MoeConfig.from_dict(raw)


@pytest.mark.parametrize('tokens', [1, 5, 17, 33])
@pytest.mark.parametrize('normalize', [False, True])
def test_local_expert_sum_matches_reference(tokens, normalize):
    torch.manual_seed(7)
    c = replace(config(), norm_topk_prob=normalize)
    modules = [ExpertParallelMLP(c, LocalCollective(rank)) for rank in range(2)]
    full_gate_up = torch.randn(c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size)
    full_down = torch.randn(c.num_experts, c.hidden_size, c.moe_intermediate_size)
    router = torch.randn(c.num_experts, c.hidden_size)
    with torch.no_grad():
        for rank, module in enumerate(modules):
            module.gate.weight.copy_(router)
            module.experts.gate_up_proj.copy_(full_gate_up[rank * 2:(rank + 1) * 2])
            module.experts.down_proj.copy_(full_down[rank * 2:(rank + 1) * 2])
    x = torch.randn(tokens, c.hidden_size)
    actual = sum(module(x) for module in modules)
    scores, indices = torch.softmax(torch.nn.functional.linear(x, router).float(), -1).topk(2, -1)
    if normalize:
        scores /= scores.sum(-1, keepdim=True)
    expected = torch.zeros_like(x)
    for token in range(tokens):
        for slot in range(2):
            expert = indices[token, slot]
            gate, up = torch.nn.functional.linear(x[token], full_gate_up[expert]).chunk(2)
            expected[token] += scores[token, slot] * torch.nn.functional.linear(
                torch.nn.functional.silu(gate) * up, full_down[expert])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_moe_layer_selection_and_checkpoint_layout(tmp_path):
    c = config()
    model = build_tp_model(c, LocalCollective(1), fused_kernels=False)
    assert not isinstance(model.model.layers[0].mlp, ExpertParallelMLP)
    assert isinstance(model.model.layers[1].mlp, ExpertParallelMLP)
    owner = torch.nn.Module()
    owner.config = c
    owner.model = torch.nn.Module()
    owner.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    owner.model.layers[0].mlp = ExpertParallelMLP(c, LocalCollective(1))
    tensors = {'model.layers.0.mlp.gate.weight': torch.ones(c.num_experts, c.hidden_size)}
    for expert in range(c.num_experts):
        prefix = f'model.layers.0.mlp.experts.{expert}'
        tensors[f'{prefix}.gate_proj.weight'] = torch.full((6, 8), float(expert))
        tensors[f'{prefix}.up_proj.weight'] = torch.full((6, 8), float(expert + 10))
        tensors[f'{prefix}.down_proj.weight'] = torch.full((8, 6), float(expert + 20))
    save_file(tensors, tmp_path / 'model.safetensors')
    shards = list(checkpoint_shards(tmp_path, owner, LocalCollective(1)))
    assert len(shards) == 7  # Router plus two local experts x three projections.
    assert owner.model.layers[0].mlp.expert_start == 2
    assert owner.model.layers[0].mlp.expert_count == 2
    bank = torch.empty_like(owner.model.layers[0].mlp.experts.gate_up_proj)
    for target, rows, value, _ in shards:
        if target.endswith('.experts.gate_up_proj'):
            bank[rows] = value
    assert torch.all(bank[0, :6] == 2)
    assert torch.all(bank[0, 6:] == 12)
    assert torch.all(bank[1, :6] == 3)
    assert torch.all(bank[1, 6:] == 13)


def test_invalid_moe_layout():
    with pytest.raises(ValueError, match='expert layout'):
        config(num_experts_per_tok=5)
    with pytest.raises(ValueError, match='divisible'):
        ExpertParallelMLP(config(num_experts=3), LocalCollective(0))


def test_fused_ep_checkpoint_writes_interleaved_storage(tmp_path):
    c = config(moe_intermediate_size=32)
    owner = torch.nn.Module()
    owner.config = c
    owner.model = torch.nn.Module()
    owner.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    mlp = ExpertParallelMLP(c, LocalCollective(0), fused_moe=True)
    owner.model.layers[0].mlp = mlp
    tensors = {'model.layers.0.mlp.gate.weight': torch.zeros(c.num_experts, c.hidden_size)}
    for expert in range(c.num_experts):
        prefix = f'model.layers.0.mlp.experts.{expert}'
        tensors[f'{prefix}.gate_proj.weight'] = torch.full((32, 8), float(expert + 1))
        tensors[f'{prefix}.up_proj.weight'] = torch.full((32, 8), float(expert + 11))
        tensors[f'{prefix}.down_proj.weight'] = torch.zeros(8, 32)
    save_file(tensors, tmp_path / 'model.safetensors')
    parameters = dict(owner.named_parameters())
    for target, rows, tensor, _ in checkpoint_shards(tmp_path, owner, LocalCollective(0)):
        parameters[target][rows].data.copy_(tensor)
    bank = mlp.experts.gate_up_proj.view(2, 64, 8)
    assert torch.all(bank[0, :32] == 11)  # up precedes gate in each 32-row tile
    assert torch.all(bank[0, 32:] == 1)
    assert torch.all(bank[1, :32] == 12)
    assert torch.all(bank[1, 32:] == 2)


def test_fused_ep_prefill_matches_unpacked_bf16_path():
    torch.manual_seed(19)
    c = config(moe_intermediate_size=32)
    plain = ExpertParallelMLP(c, LocalCollective(0))
    packed = ExpertParallelMLP(c, LocalCollective(0), fused_moe=True)
    with torch.no_grad():
        plain.gate.weight.copy_(torch.randn_like(plain.gate.weight))
        packed.gate.weight.copy_(plain.gate.weight)
        plain.experts.gate_up_proj.copy_(torch.randn_like(plain.experts.gate_up_proj))
        plain.experts.down_proj.copy_(torch.randn_like(plain.experts.down_proj))
        packed.experts.down_proj.copy_(plain.experts.down_proj)
        layout = packed.experts.gate_up_proj
        layout[:, :, 1].copy_(plain.experts.gate_up_proj[:, :32].reshape(2, 1, 32, 8))
        layout[:, :, 0].copy_(plain.experts.gate_up_proj[:, 32:].reshape(2, 1, 32, 8))
    x = torch.randn(9, 8)
    torch.testing.assert_close(packed.forward_prefill(x), plain(x), rtol=0, atol=0)


def test_fused_ep_archive_identity_and_model_gate():
    base = ParallelConfig(model='unused', world_size=4, attention_tp_size=1,
                    mode='save', archive='/archive')
    fused = replace(base, ep_fused_moe=True)
    assert 'ep_fused_moe' not in base.compatibility()
    assert fused.compatibility()['ep_fused_moe']
    assert fused.compatibility() == replace(fused, mode='load').compatibility()
    validate_model_execution(fused, {'model_type': 'qwen3_moe'})
    with pytest.raises(ValueError, match='requires a MoE model'):
        validate_model_execution(replace(fused, attention_tp_size=0), {'model_type': 'qwen3'})




def test_expert_aware_layout_required():
    runtime = ParallelConfig(model='unused', world_size=4, activation_arena=True)
    with pytest.raises(ValueError, match='expert-aware'):
        validate_model_execution(runtime, {'model_type': 'qwen3_moe'})


def test_pure_ep_keeps_attention_replicated():
    model = build_tp_model(config(decoder_sparse_step=1), LocalCollective(1),
                           fused_kernels=False, decode_fastpath=False,
                           attention_tp_size=1)
    assert model.model.layers[0].self_attn.qkv_proj.out_features == 16
    assert not isinstance(model.model.layers[0].self_attn.o_proj, RowParallelLinear)
    assert model.model.layers[0].mlp.expert_count == 2
    runtime = ParallelConfig(model='unused', world_size=2, attention_tp_size=1)
    validate_model_execution(runtime, {'model_type': 'qwen3_moe'})


def test_cli_pure_ep_worker_geometry(tmp_path, monkeypatch):
    from ember import cli
    from ember.distributed import engine as distributed_engine
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen3_moe'}))
    seen = {}

    class Engine:
        def __init__(self, config, **kwargs):
            seen['config'] = config

    monkeypatch.setattr(distributed_engine, 'DistributedEngine', Engine)
    monkeypatch.setattr(cli, '_serve', lambda *args: None)
    cli.main(['--model', str(tmp_path), '--tp-size', '1', '--ep-size', '4'])
    assert seen['config'].world_size == 4
    assert seen['config'].attention_tp_size == 1
    assert not seen['config'].decode_fastpath
    cli.main(['--model', str(tmp_path), '--tp-size', '1', '--ep-size', '4',
              '--mode', 'save', '--archive', str(tmp_path / 'archive'),
              '--overlap-weight-loading'])
    assert seen['config'].overlap_weight_loading


def test_pure_ep_init_plan_and_weight_pipeline_contract(monkeypatch):
    monkeypatch.setenv('EMBER_NONFUSED_INIT_PLAN', '1')
    from ember.execution.execution_backend import initialization_contract
    base = dict(world_size=4, attention_tp_size=1, mode='save', archive='/archive',
                attention='flashinfer', overlap_weight_loading=True)
    save = ParallelConfig(model='unused', **base)
    load = ParallelConfig(model='unused', **{**base, 'mode': 'load'})
    assert save.uses_init_plan and load.uses_init_plan
    assert initialization_contract(save).backend == 'bf16-paged-ep4'
    assert save.compatibility() == load.compatibility()
    validate_model_execution(save, {'model_type': 'qwen3_moe'})
    assert not ParallelConfig(model='unused', **{**base, 'mode': 'native',
                                          'overlap_weight_loading': False}).uses_init_plan
    monkeypatch.setenv('EMBER_NONFUSED_INIT_PLAN', '0')
    assert not save.uses_init_plan


def test_ep_attention_dp_archive_and_rank_ownership():
    base = ParallelConfig(model='unused', world_size=4, attention_tp_size=1,
                    max_batch=4, mode='save', archive='/archive')
    dp = replace(base, ep_attention_dp=True)
    assert 'ep_attention_dp' not in base.compatibility()
    assert dp.compatibility()['ep_attention_dp']
    assert dp.compatibility() == replace(dp, mode='load').compatibility()


    assert replace(dp, max_batch=8).ep_local_batch == 2
    assert replace(dp, max_batch=16).ep_local_batch == 4
    with pytest.raises(ValueError, match='EP attention DP'):
        replace(dp, attention_tp_size=4)

    class Connection:
        def __init__(self):
            self.commands = []

        def send(self, command):
            self.commands.append(command)

    engine = DistributedEngine.__new__(DistributedEngine)
    engine.config = dp
    engine._connections = [Connection() for _ in range(4)]
    engine._kv_residency = None
    engine._pending_decode = None
    from ember.distributed.layout import GroupLayout, RequestSlots
    engine._slots = RequestSlots(GroupLayout.resolve(dp, 'qwen3_moe'), 128, 16)
    engine._receive_all = lambda timeout: [{'samples': {}} for _ in range(4)]
    tasks = tuple(TokenTask(str(i), i, 0, i, (i,), 1, True, (0,)) for i in range(4))
    engine._rpc('execute', plan=StepPlan(tasks))
    assert [c.commands[-1]['plan'].tasks[0].request_id for c in engine._connections] == [
        str(i) for i in range(4)]
    engine._rpc('execute', plan=StepPlan(tasks[::-1]))
    assert [c.commands[-1]['plan'].tasks[0].request_id for c in engine._connections] == [
        str(i) for i in range(4)]
    engine._rpc('execute', plan=StepPlan((tasks[2],)))
    assert [c.commands[-1]['plan'].tasks[0].request_id for c in engine._connections] == [
        '__ep_idle_0__', '__ep_idle_0__', '2', '__ep_idle_0__']

    engine.config = replace(dp, max_batch=16)
    engine._slots = RequestSlots(GroupLayout.resolve(engine.config, 'qwen3_moe'), 128, 16)
    larger = tuple(TokenTask(str(i), i, 0, i, (i,), 1, True, (0,)) for i in range(16))
    engine._rpc('execute', plan=StepPlan(larger[:4]))
    assert [len(c.commands[-1]['plan'].tasks) for c in engine._connections] == [1] * 4
    engine._rpc('execute', plan=StepPlan(larger[:8]))
    assert [len(c.commands[-1]['plan'].tasks) for c in engine._connections] == [2] * 4
    engine._rpc('execute', plan=StepPlan(larger))
    assert [[t.request_id for t in c.commands[-1]['plan'].tasks]
            for c in engine._connections] == [[str(rank + 4 * row) for row in range(4)]
                                             for rank in range(4)]
    engine._rpc('execute', plan=StepPlan(larger[::-1]))
    assert [[t.request_id for t in c.commands[-1]['plan'].tasks]
            for c in engine._connections] == [[str(rank + 4 * row) for row in range(4)]
                                             for rank in range(4)]


def test_ep_attention_dp_greedy_projection():
    model = build_tp_model(config(), LocalCollective(0), attention_tp_size=1,
                           ep_attention_dp=True, fused_kernels=False)
    assert model.greedy_output
    hidden = torch.randn(2, model.config.hidden_size)
    torch.testing.assert_close(model._project(hidden, True),
                               model._project(hidden, False).argmax(-1))
    assert model.output_contract()['result'] == 'token_ids'


def test_ep_decode_tactic_is_shape_qualified_and_decode_only():
    class EP4(LocalCollective):
        world_size = 4
        def all_gather(self, x):
            return x.unsqueeze(0).expand(4, *x.shape)
    c = config(hidden_size=2048, moe_intermediate_size=768,
               num_experts=128, num_experts_per_tok=8)
    with torch.device('meta'):
        selected = ExpertParallelMLP(c, EP4(0), fused_moe=True, attention_dp=True)
        prefill_only = ExpertParallelMLP(c, EP4(0), fused_moe=True)
        other_shape = ExpertParallelMLP(replace(c, moe_intermediate_size=800),
                                       EP4(0), fused_moe=True, attention_dp=True)
    assert selected.decode_tactic == (64, ((64, 64), 1), ((64, 64), (1, 1), False))
    assert prefill_only.decode_tactic is None and other_shape.decode_tactic is None
    seen = []
    def observe(x, *, tactic=None):
        seen.append((tuple(x.shape), tactic))
        return x
    selected.forward = observe
    x = torch.ones(1, 2048)
    torch.testing.assert_close(selected.forward_decode(x), x)
    selected(x)  # ordinary/fused prefill call does not inherit the decode tactic
    assert seen == [((4, 2048), selected.decode_tactic), ((1, 2048), None)]
