"""Real CPU projection, checkpoint, graph-address and deployment checks."""
from concurrent.futures import Future
from dataclasses import asdict
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM, load_qwen3
from ember.models.qwen3_tp import load_qwen3_tp
from ember.weights.lora import activate, open_plan, prepare


@pytest.fixture
def base(tmp_path):
    root = tmp_path / 'base'
    root.mkdir()
    config = Qwen3Config(48, 32, 64, 2, 8, 4, 8, 1e-6, 10000.0, True, False)
    model = Qwen3ForCausalLM(config)
    (root / 'config.json').write_text(json.dumps(dict(model_type='qwen3', **asdict(config))))
    weights = dict(model.named_parameters())
    for n in range(2):
        save_file({k: v.detach() for k, v in list(weights.items())[n::2]}, root / f'{n}.safetensors')
    return root


def bundle(root, tag, targets, *, options=None, bad_shape=False):
    adapter = root.parent / tag
    adapter.mkdir()
    config = dict(peft_type='LORA', r=2, lora_alpha=4, bias='none')
    config.update(options or {})
    (adapter / 'adapter_config.json').write_text(json.dumps(config))
    params = {k: v for f in root.glob('*.safetensors') for k, v in load_file(f).items()}
    factors, delta = {}, {}
    scale = 4 / (2 ** 0.5 if config.get('use_rslora') else 2)
    for name in targets:
        key = 'model.layers.0.' + name + '_proj'
        rows, cols = params[key + '.weight'].shape
        a = torch.randn(2, cols + int(bad_shape)) * 0.05
        b = torch.randn(rows, 2) * 0.05
        factors['base_model.model.' + key + '.lora_A.weight'] = a
        factors['base_model.model.' + key + '.lora_B.weight'] = b
        delta[key + '.weight'] = scale * (b @ a)
    save_file(factors, adapter / 'adapter_model.safetensors')
    output = adapter / 'prepared'
    info = prepare(root, adapter, output)
    assert info['projections'] == len(targets)
    return open_plan(root, output), delta


ALL = ('self_attn.q', 'self_attn.k', 'self_attn.v', 'self_attn.o',
       'mlp.gate', 'mlp.up', 'mlp.down')


def local(base, rank, width, optimized=True, dtype=torch.float32):
    collective = SimpleNamespace(rank=rank, world_size=width, all_reduce=lambda x: x)
    return load_qwen3_tp(base, collective, optimized=optimized, device='cpu', dtype=dtype)


def logits(model):
    c = model.config
    cache = PagedKVStore(CacheGeometry(c.num_hidden_layers, 4, 4, c.num_key_value_heads, c.head_dim),
                         device='cpu', dtype=torch.float32)
    with torch.inference_mode():
        return model.prefill_chunk(torch.tensor([1, 3, 5]), torch.tensor([4, 5, 6]),
                                   torch.tensor([], dtype=torch.long), cache, sample=True)


@pytest.mark.parametrize('optimized', [False, True])
def test_full_decoder_swap_and_remove(base, optimized):
    first, delta = bundle(base, 'a', ALL)
    second, delta2 = bundle(base, 'b', ['self_attn.v'], options={'use_rslora': True})
    model = local(base, 0, 1, optimized)
    config = ParallelConfig(str(base), world_size=1, optimized=optimized)
    ptrs = {k: p.data_ptr() for k, p in model.named_parameters()}
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    original = logits(model)
    for plan, changes in [(first, delta), (second, delta2), (None, {})]:
        result = activate(model, config, 0, plan)
        assert result['projections'] == len(changes)
        oracle = load_qwen3(base, device='cpu', dtype=torch.float32)
        with torch.no_grad():
            for k, v in oracle.named_parameters():
                if k in changes:
                    v.add_(changes[k])
        torch.testing.assert_close(logits(model), logits(oracle), atol=3e-6, rtol=1e-5)
        if plan:
            assert not torch.equal(logits(model), original)
        assert ptrs == {k: p.data_ptr() for k, p in model.named_parameters()}
    for k, p in model.named_parameters():
        assert torch.equal(p, before[k])


@pytest.mark.parametrize('width', [1, 2, 4])
def test_packed_bf16_rank_and_image_views(base, width):
    plan, delta = bundle(base, 'a', ALL)
    config = ParallelConfig(str(base), world_size=width)
    for rank in range(width):
        m = local(base, rank, width, dtype=torch.bfloat16)
        params = dict(m.named_parameters())
        image = SimpleNamespace(from_image=True, config=m.config, weights=params)
        baseline = {k: v.clone() for k, v in params.items()}
        # Independent oracle in HF naming order. Split before concatenating.
        def shard(part, axis=0):
            k = 'model.layers.0.' + part + '_proj.weight'
            return delta[k].chunk(width, dim=axis)[rank]
        changes = {
            'self_attn.qkv': torch.cat([shard('self_attn.' + p) for p in 'qkv']),
            'self_attn.o': shard('self_attn.o', 1),
            'mlp.gate_up': torch.cat([shard('mlp.gate'), shard('mlp.up')]),
            'mlp.down': shard('mlp.down', 1),
        }
        activate(image, config, rank, plan)
        for name, update in changes.items():
            key = 'model.layers.0.' + name + '_proj.weight'
            torch.testing.assert_close(params[key], (baseline[key].float() + update).bfloat16())
        activate(image, config, rank, None)
        assert all(torch.equal(v, baseline[k]) for k, v in params.items())


def test_pure_ep_replicates_attention(base):
    from ember.models.dense_tp import load_dense_tp
    from ember.models.expert_parallel import ExpertParallelMLP
    from ember.models.qwen3_moe import Qwen3MoeConfig
    from tests.test_expert_parallel import LocalCollective

    # Turn layer 1 into a real expert layer. Layer 0 remains dense.
    raw = json.loads((base / 'config.json').read_bytes())
    raw.update(model_type='qwen3_moe', decoder_sparse_step=2,
               num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
    (base / 'config.json').write_text(json.dumps(raw))
    prefix = 'model.layers.1.mlp.'
    weights = {k: v.clone() for f in base.glob('*.safetensors')
               for k, v in load_file(f).items() if not k.startswith(prefix)}
    weights[prefix + 'gate.weight'] = torch.randn(4, 32)
    for expert in range(4):
        for name in ('gate', 'up', 'down'):
            shape = (32, 16) if name == 'down' else (16, 32)
            weights[f'{prefix}experts.{expert}.{name}_proj.weight'] = torch.randn(shape)
    for n in range(2):
        save_file(dict(list(weights.items())[n::2]), base / f'{n}.safetensors')
    cfg = Qwen3MoeConfig.from_dict(raw)
    plan, delta = bundle(base, 'a', ['self_attn.q'])
    config = ParallelConfig(str(base), world_size=2, attention_tp_size=1)
    results = []
    for rank in (0, 1):
        m = load_dense_tp(base, cfg, LocalCollective(rank), device='cpu', dtype=torch.float32,
                          attention_tp_size=1)
        mlp = m.model.layers[1].mlp
        assert isinstance(mlp, ExpertParallelMLP)
        saved = mlp.experts.down_proj.clone()
        qkv = m.model.layers[0].self_attn.qkv_proj.weight
        before = qkv.clone()
        activate(m, config, rank, plan)
        results.append(qkv.clone())
        expected = delta['model.layers.0.self_attn.q_proj.weight']
        torch.testing.assert_close(qkv[:len(expected)], before[:len(expected)] + expected)
        assert torch.equal(saved, mlp.experts.down_proj)
        activate(m, config, rank, None)
        assert torch.equal(qkv, before)
    assert torch.equal(*results)


def test_reject_invalid_and_replaced_input(base):
    with pytest.raises(ValueError, match='shape'):
        bundle(base, 'bad', ['mlp.up'], bad_shape=True)
    with pytest.raises(ValueError, match='use_dora'):
        bundle(base, 'dora', ['mlp.up'], options={'use_dora': True})
    plan, _ = bundle(base, 'a', ['self_attn.q'])
    (base.parent / 'a/prepared/factors.safetensors').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        activate(local(base, 0, 1), ParallelConfig(str(base), world_size=1), 0, plan)
    (base / 'config.json').write_text('{}')
    with pytest.raises(ValueError, match='base checkpoint'):
        open_plan(base, plan['path'])


def test_replica_idle_command_and_prefix_invalidation(base):
    plan, _ = bundle(base, 'a', ['self_attn.q'])
    e = DistributedEngine.__new__(DistributedEngine)
    e.config = ParallelConfig(str(base), world_size=2)
    e.scheduler = SimpleNamespace(has_work=True, prefix=Mock())
    e._rpc = Mock(return_value=[dict(digest=plan['digest'])] * 2)
    e._lora = None
    def enqueue(op, **arguments):
        future = Future()
        e._admit(dict(op=op, arguments=arguments, future=future))
        return future.result()
    e._diagnostic = enqueue
    with pytest.raises(RuntimeError, match='idle'):
        e.set_lora(plan['path'])
    e._rpc.assert_not_called()
    e.scheduler.prefix.clear.assert_not_called()
    e.scheduler.has_work = False
    e.set_lora(plan['path'])
    e.scheduler.prefix.clear.assert_called_once()
    assert e._lora == plan
    with pytest.raises(RuntimeError, match='inconsistent'):
        e._confirm_lora(None, [dict(digest=None), dict(digest='stale')])
    assert e._lora == plan
    e._rpc.return_value = [dict(digest=None)] * 2
    e.set_lora(None)
    assert e._lora is None


def test_cli_forwards_prepared_directory():
    from ember.cli import main
    with patch('ember.distributed.engine.DistributedEngine') as factory:
        factory.return_value.generate.return_value = {}
        main(['--model', 'qwen', '--lora', 'prepared', '--prompt', 'test'])
        assert factory.call_args.kwargs['lora'] == 'prepared'


def _run_tp(rank, root, plan, delta, rendezvous):
    import torch.distributed as dist
    from tests.test_qwen3_tp import CPUCollective
    from ember.weights.lora import prefetch

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    try:
        pending = prefetch(plan)
        model = load_qwen3_tp(root, CPUCollective(rank, 2), device='cpu', dtype=torch.float32)
        config = ParallelConfig(str(root), world_size=2)
        timing = activate(model, config, rank, plan, prepared=pending)
        assert timing['prepare_seconds'] > 0 and timing['wait_seconds'] >= 0
        oracle = load_qwen3(root, device='cpu', dtype=torch.float32)
        with torch.no_grad():
            for key, tensor in oracle.named_parameters():
                if key in delta:
                    tensor.add_(delta[key])
        torch.testing.assert_close(logits(model), logits(oracle), atol=1e-5, rtol=1e-5)
        def decode(m):
            c = m.config
            cache = PagedKVStore(CacheGeometry(2, 4, 4, c.num_key_value_heads, c.head_dim),
                                 device='cpu', dtype=torch.float32)
            with torch.inference_mode():
                return torch.cat([
                    m(torch.tensor([i + 2]), torch.tensor([i]), torch.tensor([4 + i]),
                      torch.arange(4, i + 5)[None], torch.tensor([i + 1]), cache)
                    for i in range(3)])
        torch.testing.assert_close(decode(model), decode(oracle), atol=1e-5, rtol=1e-5)
        activate(model, config, rank, None)
        clean = load_qwen3(root, device='cpu', dtype=torch.float32)
        torch.testing.assert_close(decode(model), decode(clean), atol=1e-5, rtol=1e-5)
        assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def test_two_process_tp_prefill_decode_and_unload(base):
    plan, delta = bundle(base, 'a', ALL)
    url = (base.parent / 'gloo').as_uri()
    torch.multiprocessing.spawn(_run_tp, args=(base, plan, delta, url), nprocs=2)


def test_worker_dispatch_keeps_the_base_contract(base):
    from ember.execution.planning import GroupPlan
    engine = DistributedEngine.__new__(DistributedEngine)
    engine.config = ParallelConfig(str(base), world_size=1)
    engine.identity = {'model': {'model_type': 'qwen3'}}
    engine.group_plan = GroupPlan.resolve(engine.config, 'qwen3')
    engine.saved_attention = None
    engine._spawn_workers = Mock(return_value='cpu')
    sent = []
    engine._send_all = sent.append
    engine._start_workers()
    engine._lora, _ = bundle(base, 'a', ALL)
    engine._start_workers()
    assert sent[1].pop('lora') == engine._lora
    assert sent[0] == sent[1] and 'lora' not in sent[0]


@pytest.mark.parametrize('optimized',[False,True])
def test_per_request_lora_decoder_and_projection_rows(base, optimized):
    from ember.weights.batched_lora import AdapterBank
    plans = {k:bundle(base,k,ALL)[0] for k in ('left','right')}
    model = local(base,0,1,optimized)
    config = ParallelConfig(str(base),world_size=1,optimized=optimized)
    bank = AdapterBank(model,config,0,plans)
    original = logits(model)
    for alias,plan in plans.items():
        merged = local(base,0,1,optimized)
        activate(merged,config,0,plan)
        with bank.route(model,[alias],[SimpleNamespace(token_ids=(1,3,5))],True):
            torch.testing.assert_close(logits(model),logits(merged),atol=3e-6,rtol=1e-5)
    assert torch.equal(logits(model),original)
    name = 'model.layers.0.self_attn.'+('qkv_proj' if optimized else 'q_proj')
    x = torch.randn(6,32)
    keys = ['right',None,'left','right']
    tasks = [SimpleNamespace(token_ids=range(n)) for n in (1,2,2,1)]
    layer = model.get_submodule(name)
    with bank.route(model,keys,tasks,True):
        result = layer(x)
    for i,k in enumerate(['right',None,None,'left','left','right']):
        merged = local(base,0,1,optimized)
        if k:
            activate(merged,config,0,plans[k])
        torch.testing.assert_close(result[i],merged.get_submodule(name)(x[i]),atol=3e-6,rtol=1e-5)


def test_adapter_isolated_prefix_and_partial_pages():
    from ember.scheduling.scheduler import Scheduler, Request
    s = Scheduler(max_batch=1,max_context=24,block_size=2,num_blocks=32)
    for i,key in enumerate([None,'a','b','a',None]):
        r = Request(str(i),(1,2,3,4,5),1,adapter=key)
        s.submit(r)
        s._admit()
        assert r.processed == (4 if i>=3 else 0)
        if not r.processed:
            s.full_prefill_slots(str(i))
            s.complete_full_prefill(str(i),6)
        else:
            p = s.plan()
            assert p.tasks[0].token_id==5
            s.complete(p,{str(i):6})
    s.prefix.clear()
    assert s.blocks.free_count==s.blocks.capacity


def test_concurrent_prefill_producers_are_scoped_to_adapter():
    from ember.scheduling.scheduler import Scheduler, Request
    s = Scheduler(max_batch=5,max_context=16,block_size=2,num_blocks=24)
    for i,key in enumerate((None,'a','b',None,'a')):
        s.submit(Request(str(i),(1,2,3,4),2,adapter=key))
    plan = s.plan_iteration(token_budget=64,chunk_size=8)
    assert [r.request_id for r in plan.prefills]==['0','1','2']
    for c in plan.prefills:
        s.complete_chunk(c,6)
    again = s.plan_iteration(token_budget=64,chunk_size=8)
    assert s.get('3').blocks[0] == s.get('0').blocks[0]
    assert s.get('4').blocks[0] == s.get('1').blocks[0]
    assert len({s.get(str(i)).blocks[0] for i in range(3)})==3
    assert len(again.prefills)==2
