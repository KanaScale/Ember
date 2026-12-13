"""EP4 shared prefill layout and owner-local decode boundaries."""
from dataclasses import replace
import json

import pytest

from ember.distributed.config import ParallelConfig
from ember.distributed.layout import GroupLayout, RequestSlots
from ember.scheduling.scheduler import DeviceToken, Request, Scheduler, StepPlan, TokenTask


def ep(**kwargs):
    return ParallelConfig('model', world_size=4, attention_tp_size=1,
                          ep_attention_dp=True, ep_fused_moe=True,
                          max_batch=16, max_context=4096, **kwargs)


def test_ep_chunk_defaults_and_archive(tmp_path):
    current = ep(mode='save', archive=str(tmp_path))
    assert current.prefill_chunk_size == 2048 and current.uses_ep_turnover
    assert not current.uses_turnover
    disabled = replace(current, optimize_turnover=False)
    assert disabled.compatibility() == current.compatibility()
    assert not disabled.uses_ep_turnover
    assert ParallelConfig('model', max_context=4096).prefill_chunk_size == 128
    for size in (128, 2048):
        saved = replace(current, prefill_chunk_size=size)
        (tmp_path / 'complete.json').write_text(json.dumps(
            {'identity': {'configuration': saved.compatibility()}}))
        loaded = ep(mode='load', archive=str(tmp_path))
        assert loaded.compatibility() == saved.compatibility()
        assert loaded.uses_ep_turnover == (size == 2048)
    assert ep(mode='load', archive=str(tmp_path), prefill_chunk_size=128).prefill_chunk_size == 128


def test_ep_coalescing_and_mixed_budget():
    c = ep(coalesce_prefill=True)
    assert c.prefill_capacity == 8192
    assert c.compatibility() != ep().compatibility()
    assert replace(c, batch_token_budget=8192, mixed_forward=True).compatibility() == c.compatibility()
    with pytest.raises(ValueError):
        replace(c, batch_token_budget=8193)
    with pytest.raises(ValueError):
        replace(c, ep_attention_dp=False)


def test_mixed_requires_replicated_kv():
    slots = RequestSlots(GroupLayout.resolve(ep(), 'qwen3_moe'), 128, 16)
    task = TokenTask('a', 3, 17, 17, (), 18, True)
    plan = StepPlan((task, replace(task, request_id='b')))
    assert slots.can_mix(plan, None)
    assert not slots.can_mix(StepPlan((replace(task, token_id=DeviceToken(0, 1)),)), None)
    assert not slots.can_mix(StepPlan((replace(task, sample=False),)), None)
    assert not slots.can_mix(plan, plan)
    slots.owners['b'] = 3
    assert not slots.can_mix(plan, None)


@pytest.mark.parametrize('relay', [False, True])
@pytest.mark.parametrize('shared', [False, True])
def test_prefix_excludes_owner_local_decode(relay, shared):
    s = Scheduler(max_batch=2, max_context=16, block_size=2, num_blocks=12,
                  shared_decode_kv=shared)
    s.submit(Request('a', (10, 11, 12), 2))
    step = s.plan_iteration(token_budget=8, chunk_size=6)
    s.complete_chunk(step.prefills[0], 13)
    step = s.plan_iteration(token_budget=8, chunk_size=6)
    s.complete_copies(step.copies)
    if relay:
        pending = s.submit_decode(step.decode, 0)
        s.resolve_decode(pending, {'a': 14})
    else:
        s.complete(step.decode, {'a': 14})
    # Reuse the partial prompt page, never a private fourth token.
    matched, _ = s.prefix.match((10, 11, 12, 13, 15))
    assert matched == (4 if shared else 3)
