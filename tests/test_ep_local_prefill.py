"""Complete, balanced EP prefills must retain their owner through decode."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from ember.distributed.layout import GroupLayout, RequestSlots
from ember.scheduling.scheduler import ChunkPlan, Request, Scheduler


def config():
    return ParallelConfig('model', world_size=4, attention_tp_size=1,
                          max_batch=16, max_context=4096, ep_attention_dp=True,
                          ep_fused_moe=True, ep_prefill_dp=True, coalesce_prefill=True)


def test_local_prefill_is_runtime_only():
    c = config()
    assert c.compatibility() == replace(c, ep_prefill_dp=False).compatibility()
    assert 'ep_one_shot' not in c.compatibility()
    assert replace(c, ep_one_shot=True).compatibility()['ep_one_shot']
    with pytest.raises(ValueError):
        replace(c, ep_attention_dp=False)


def test_rank_assignment_and_rpc():
    engine = object.__new__(DistributedEngine)
    engine.config = config()
    engine._pending_decode = engine._kv_residency = None
    engine._slots = RequestSlots(GroupLayout.resolve(engine.config, 'qwen3_moe'), 100, 16)
    chunks = tuple(ChunkPlan(str(i), 0, (i, 2), (), (), True) for i in range(8))
    assert not engine._slots.assign_prefill(chunks[:-1], None)
    for bad in [dict(start=1), dict(sample=False), dict(token_ids=(1,))]:
        assert not engine._slots.assign_prefill((replace(chunks[0], **bad),) + chunks[1:], None)
    assert engine._slots.owners == {}
    assert engine._slots.assign_prefill(chunks, None)
    assert not engine._slots.assign_prefill(chunks, None)
    engine._connections = [Mock() for _ in range(4)]
    engine._receive_all = Mock(return_value=[])
    tables = tuple((i,) for i in range(8))
    engine._rpc('prefill_batch', chunks=chunks, block_tables=tables, ep_local=True, copies=())
    for rank, conn in enumerate(engine._connections):
        cmd = conn.send.call_args.args[0]
        assert cmd['chunks'] == chunks[rank::4]
        assert cmd['block_tables'] == tables[rank::4]
        for row, chunk in enumerate(cmd['chunks']):
            assert engine._slots.owners[chunk.request_id] == rank * engine.config.ep_local_batch + row


def test_owner_local_prompt_never_enters_shared_cache():
    s = Scheduler(max_batch=1, max_context=16, block_size=2, num_blocks=16, shared_decode_kv=False)
    s.submit(Request('r', (1, 2, 3, 4), 1))
    step = s.plan_iteration(token_budget=8, chunk_size=6)
    s.complete_chunk(step.prefills[0], 5, shared_kv=False)
    assert s.prefix.match((1, 2, 3, 4, 5)) == (0, ())
