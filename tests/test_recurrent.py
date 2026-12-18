import json
import pytest
import torch

from ember.cache.recurrent import RecurrentPlan, RecurrentState
from ember.models.gated_delta import GatedDelta
from ember.resources.execution_resources import ExecutionResources
from ember.scheduling.recurrent import RecurrentScheduler
from ember.scheduling.scheduler import Request
from tests.test_resource_schema import scope


def pool(layers=(0,), checkpoints=2):
    return RecurrentState(RecurrentPlan(layers, 2, checkpoints, 1, 2, 3, 4, 4, 'float32'), 'cpu')


def test_contract_and_fresh_load():
    state = pool((0, 2))
    state.acquire('a')
    state.matrix[0].fill_(8)
    saved = ExecutionResources(scope())
    state.register_resources(saved)
    saved.seal()
    record = json.loads(json.dumps(saved.description()))
    spec = record['contracts']['recurrent']
    new = RecurrentState(RecurrentPlan.restore(spec), 'cpu')
    bound = ExecutionResources(scope())
    new.register_resources(bound)
    bound.seal(record['plan'])
    assert saved.digest == bound.digest
    assert bound.plan.storage_bytes == new.history.nbytes + new.matrix.nbytes
    assert not new.live and not new.saved
    new.acquire('b')
    assert not new.matrix[0].any()
    spec['matrix'][-1] += 1
    with pytest.raises(ValueError):
        RecurrentPlan.restore(spec)


def test_local_shapes():
    config = dict(linear_num_key_heads=4, linear_num_value_heads=8,
                  linear_key_head_dim=16, linear_value_head_dim=32,
                  linear_conv_kernel_dim=4, layer_types=['full_attention', 'linear_attention'])
    assert RecurrentPlan.from_config(config, 3, 1, tp=2).description()['matrix'] == [4, 1, 4, 16, 32]
    with pytest.raises(ValueError):
        RecurrentPlan.from_config(config, 1, tp=3)


def advance(x, h, m):
    m.add_(x.sum())
    h.add_(x.sum())
    return x


def test_partial_layer_failure_cannot_publish():
    state = pool((0, 2))
    state.acquire('a')
    x = torch.ones(2, 4)
    state.update('a', 0, 0, advance, x)
    with pytest.raises(ValueError):
        state.checkpoint('a', (1, 2))
    with pytest.raises(ValueError):
        state.update('a', 0, 2, advance, x[:1])
    state.update('a', 0, 2, advance, x)
    state.checkpoint('a', (1, 2))
    with pytest.raises(ValueError):
        state.update('a', 1, 0, advance, x)
    with pytest.raises(ZeroDivisionError):
        state.update('a', 2, 0, lambda *args: 1/0, x)
    with pytest.raises(ValueError):
        state.update('a', 2, 0, advance, x)
    state.release('a')
    state.acquire('b')
    assert not state.history[0].any() and not state.matrix[0].any()


def test_gated_delta_chunk_branch_resume_and_eviction():
    state = pool(checkpoints=1)
    p = state.plan
    torch.manual_seed(37)
    def w(*shape):
        return torch.randn(*shape) * .2
    op = GatedDelta(p, {'in_proj_qkv.weight': w(14, 8), 'conv1d.weight': w(14, 1, 4),
                         'in_proj_z.weight': w(8, 8), 'out_proj.weight': w(8, 8),
                         'in_proj_b.weight': w(2, 8), 'in_proj_a.weight': w(2, 8),
                         'dt_bias': w(2), 'A_log': w(2), 'norm.weight': w(4)}, 1e-6)
    x = torch.randn(9, 8)
    state.acquire('a')
    y = state.update('a', 0, 0, op, x)
    state.resume('a', ())
    torch.testing.assert_close(state.update('a', 0, 0, op, x[:2]), y[:2])
    state.checkpoint('a', (1, 2))
    state.acquire('b', (1, 2))
    state.update('b', 2, 0, op, -x[2:5])
    torch.testing.assert_close(state.update('a', 2, 0, op, x[2:]), y[2:])
    state.resume('b', (1, 2))
    for i in range(2, 9):
        torch.testing.assert_close(state.update('b', i, 0, op, x[i:i+1]), y[i:i+1])
    torch.testing.assert_close(state.matrix[0], state.matrix[1])
    torch.testing.assert_close(state.history[0], state.history[1])
    state.checkpoint('b', tuple(range(9)))
    with pytest.raises(ValueError):
        state.resume('a', (1, 2))


def schedule(state, blocks):
    return RecurrentScheduler(state, max_batch=2, max_context=16, block_size=2, num_blocks=blocks)


def step(s):
    plan = s.plan()
    samples = {}
    for t in plan.tasks:
        s.state.update(t.request_id, t.position, 0, advance, torch.tensor([[t.token_id]]))
        if t.sample:
            samples[t.request_id] = 6
    s.complete(plan, samples)
    return plan


def test_admit_common_boundary_cow_and_abort():
    state = pool(checkpoints=1)
    s = schedule(state, 10)
    s.submit(Request('a', (1, 2, 3), 1))
    while s.has_work:
        step(s)
    s.submit(Request('b', (1, 2, 3, 8), 2))
    assert step(s).tasks[0].position == 3
    assert s.cow_copies == 1 and s.prefix.hit_tokens == 3
    assert (state.matrix[state.live['b']] == 14).all()
    s.abort('b')
    s.submit(Request('c', (1, 2, 3, 9), 1))
    assert step(s).tasks[0].position == 0  # KV for 3 remains but its state is gone.
    s.abort('c')
    assert len(state.free) == 2 and not state.live


def test_preempt_rebuild_and_pending_cancel():
    state = pool()
    s = schedule(state, 3)
    for name in ('a', 'b', 'c'):
        s.submit(Request(name, (1, 2, 3), 1))
    step(s)
    s.abort('c')
    step(s)
    step(s)
    assert s.preemptions == 1 and not state.live
    assert step(s).tasks[0].position == 0
    assert (state.matrix[state.live['b']] == 1).all()
    while s.has_work:
        step(s)
    assert not state.live


def test_snapshot_selection_and_adapter_namespace():
    state = pool(checkpoints=2)
    s = schedule(state, 10)
    s.submit(Request('source', (1, 2, 3, 4, 5), 1))
    for _ in range(3):
        p = s.plan_iteration(token_budget=2, chunk_size=2)
        c, = p.prefills
        state.update('source', c.start, 0, advance, torch.tensor(c.token_ids)[:, None])
        s.complete_chunk(c, 0 if c.sample else None)
    assert list(state.saved) == [(1, 2, 3, 4), (1, 2, 3, 4, 5)]
    s.submit(Request('fork', (1, 2, 3, 4, 5, 6, 7), 1))
    s._admit()
    assert state.position['fork'] == 5
    s.abort('fork')
    s.submit(Request('branch', (1, 2, 3, 4, 9), 1))
    s._admit()
    assert state.position['branch'] == 4
    assert (state.matrix[state.live['branch']] == 10).all()
    s.abort('branch')
    s.submit(Request('other', (1, 2, 3, 4, 5, 6), 1, adapter='other'))
    s._admit()
    assert not state.position['other']
    s.abort('other')
