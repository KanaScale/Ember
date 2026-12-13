from dataclasses import asdict, replace

import pytest

from ember.distributed.config import ParallelConfig
from ember.execution.policy import SCHEDULING_FEATURES
from tests.test_mixed_prefill_budget import config


def test_policy_is_derived_once_and_does_not_change_archive_identity():
    c = replace(config(), world_size=1, max_batch=4, prefill_chunk_size=2048,
                prefill_token_relay=True, mixed_forward=True, batch_token_budget=2052)
    off = replace(c, optimize_turnover=False)
    assert c.schedule.graph_policy == 'pack'
    assert c.schedule.mixed_fa2 and not c.schedule.kv_leaf_candidates
    assert not off.schedule.graph_policy and not off.schedule.mixed_fa2
    assert c.compatibility() == off.compatibility()
    assert 'schedule' not in asdict(c)
    assert ParallelConfig(**asdict(c)).schedule == c.schedule
    assert len({f.name for f in SCHEDULING_FEATURES}) == len(SCHEDULING_FEATURES)


def test_owner_local_pack_does_not_enable_tp_only_features():
    c = ParallelConfig('model', world_size=4, attention_tp_size=1, max_batch=16,
                       max_context=4096, ep_attention_dp=True, ep_fused_moe=True,
                       coalesce_prefill=True, coalesce_requests=16, batch_token_budget=32768,
                       ep_decode_relay=True, ep_prefill_dp=True)
    p = c.schedule
    assert p.graph_policy == 'pack' and p.local_prefill and p.owner_relay
    assert not p.kv_leaf_candidates and not p.mixed_fa2 and not p.prefill_relay
    assert p.iteration_options(16) == dict(chunk_size=2048, coalesce_tokens=32768,
        token_budget=2064, batch_token_budget=32768, mixed_prefill_tokens=0)
    assert not replace(c, optimize_turnover=False).schedule.graph_policy
    with pytest.raises(ValueError, match='local_prefill'):
        replace(c, ep_prefill_dp=True, coalesce_prefill=False, coalesce_requests=4, batch_token_budget=0)
