"""Host-side TP4 turnover policy and archive compatibility."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ember.cache.kv_residency import KVResidencyTracker
from ember.execution.prefill_attention import PagedChunkAttention, _mixed_wrapper
from ember.scheduling.scheduler import Scheduler, Request
from tests.test_mixed_prefill_budget import config


class TurnoverTests(unittest.TestCase):
    def test_runtime_only(self):
        cfg = replace(config(), coalesce_requests=16, prefill_token_relay=True, mixed_forward=True,
                      batch_token_budget=2048, elastic_kv=True, device_memory_budget_mib=24576)
        off = replace(cfg, optimize_turnover=False)
        self.assertTrue(cfg.uses_turnover)
        self.assertFalse(off.uses_turnover)
        self.assertEqual(cfg.compatibility(), off.compatibility())
        self.assertNotIn('optimize_turnover', cfg.compatibility())
        self.assertFalse(replace(cfg, batch_token_budget=0).uses_turnover)
        self.assertFalse(replace(cfg, mixed_backbone='62x32:fa2').uses_turnover)

    def test_fixed_kv_replica_packs_only_with_batch_budget(self):
        replica = replace(config(), world_size=1, max_batch=4, prefill_chunk_size=2048,
                          prefill_token_relay=True, mixed_forward=True, batch_token_budget=8192)
        self.assertTrue(replica.uses_turnover)
        self.assertFalse(replace(replica, batch_token_budget=0).uses_turnover)
        off = replace(replica, optimize_turnover=False)
        self.assertFalse(off.uses_turnover)
        self.assertEqual(replica.compatibility(), off.compatibility())
        for width in (2, 4):
            fixed = replace(replica, world_size=width)
            self.assertTrue(fixed.uses_turnover)
            self.assertFalse(fixed.schedule.kv_leaf_candidates)

    def test_compact_replica_saves_only_one_chunk_and_decode_rows(self):
        from ember.execution.prefill_shapes import graph_shapes
        replica = replace(config(), world_size=1, max_batch=4, prefill_chunk_size=2048,
                          coalesce_requests=1, prefill_token_relay=True, mixed_forward=True,
                          batch_token_budget=2052)
        self.assertEqual(replica.prefill_capacity, 2052)
        self.assertEqual(replica.compatibility()['coalesce_requests'], 1)
        self.assertEqual(max(rows for rows, _ in graph_shapes(replica)), 2052)
        self.assertIn((64, 4), graph_shapes(replica))
        with self.assertRaises(ValueError):
            replace(replica, batch_token_budget=2053)
        for width in (2, 4):
            self.assertEqual(graph_shapes(replace(replica, world_size=width)), graph_shapes(replica))
        with self.assertRaises(ValueError):
            replace(replica, prefill_graphs=False, coalesce_prefill=False, batch_token_budget=0)

    def test_backend_resets_for_each_plan(self):
        class Auto:
            def _determine_auto_backend(self, backend):
                return backend

        a = object.__new__(PagedChunkAttention)
        a.turnover = True
        a.wrapper = _mixed_wrapper(Auto)()
        a._plan_metadata = Mock()
        for mixed, lengths, auto, expected in (
                (True, [1, 1, 128], 'fa3', 'fa2'), (False, [1, 1, 128], 'fa3', 'fa3'),
                (True, [1, 128], 'fa3', 'fa3'), (True, [1, 1, 128], 'fa2', 'fa2')):
            chunks = [SimpleNamespace(start=0, token_ids=range(n)) for n in lengths]
            a.plan_batch(chunks, [range(8)] * len(chunks), page_size=16, num_qo_heads=8,
                         num_kv_heads=2, head_dim=128, dtype=None, mixed=mixed)
            self.assertEqual(a.wrapper._determine_auto_backend(auto), expected)
        self.assertEqual(a.wrapper.fa2_overrides, 1)

    def test_same_group_order_with_copy_pin_and_cross_group_children(self):
        def reclaim(filtered):
            s = Scheduler(max_batch=4, max_context=64, block_size=4, num_blocks=129)
            s.configure_budget(KVResidencyTracker(4), 5)
            s.prefix.leaf_candidates = filtered
            a = s.blocks
            pages = a.reserve('seed', 18)
            s.prefix.publish(tuple(range(40)), pages[:10])
            for page in pages[10:]:
                s.prefix.publish((page, 100, 101, 102), (page,))
            a.retain(8)
            a.release('seed')
            order = []
            for pinned in (True, False):
                if not pinned:
                    a.drop(8)
                while s.prefix.evict_physical_group():
                    order.append(sorted(s.prefix.groups))
                if pinned:
                    self.assertTrue({1, 2}.issubset(s.prefix.groups))
            self.assertEqual(a._free.live_groups, 1)
            return order

        self.assertEqual(reclaim(True), reclaim(False))

    def test_pack_without_mixed_graph_routes(self):
        s = Scheduler(max_batch=2, max_context=256, block_size=16, num_blocks=16)
        s.configure_budget(KVResidencyTracker(4), 2)
        s.configure_graph_schedule('pack', ())
        s.prefix.leaf_candidates = True
        for key, token, length in [('old', 3, 96), ('new', 4, 112)]:
            s.submit(Request(key, (token,) * length, 1))
            plan = s.plan_iteration(token_budget=192, chunk_size=128, coalesce_tokens=2048,
                                    batch_token_budget=2048)
            self.assertEqual(plan.token_count, length)
            s.complete_chunk(plan.prefills[0], 7)
        self.assertEqual(s.preemptions, 0)
        self.assertGreater(s.graph_stats['expanded_chunks'], 0)
