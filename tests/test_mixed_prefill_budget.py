"""CPU contracts for independently budgeted mixed prefill and shape diagnostics."""
from dataclasses import replace
import unittest

from ember.execution.prefill_shapes import graph_key, graph_shapes
from ember.scheduling.scheduler import DeviceToken, Request, Scheduler
from ember.scheduling.scheduling_profile import SchedulingProfile
from ember.distributed.config import ParallelConfig


def config():
    return ParallelConfig('model', world_size=4, mode='load', archive='archive', max_batch=64,
                    max_context=4096, decode_fastpath=True, operator_resources=True,
                    worker_prepare_overlap=True, prefill_decode_overlap=True,
                    prefill_graphs=True, prefill_tail_graphs=True, coalesce_prefill=True)


def mixed_scheduler(decode_count=1):
    s = Scheduler(max_batch=64, max_context=1024, block_size=16, num_blocks=512)
    for i in range(decode_count):
        s.submit(Request(f'd{i}', (i + 1,), 8))
    first = s.plan_iteration(token_budget=192, chunk_size=128)
    for c in first.prefills:
        s.complete_chunk(c, 7)
    for i in range(8):
        s.submit(Request(f'p{i}', tuple(range(1000 * (i + 1), 1000 * (i + 1) + 512)), 8))
    return s


class MixedPrefillBudgetTests(unittest.TestCase):
    def plan(self, s, budget=0):
        return s.plan_iteration(token_budget=192, chunk_size=128, coalesce_tokens=512,
                                mixed_prefill_tokens=budget)

    def test_decode_count_does_not_fragment_independent_prefill_budget(self):
        for count in (1, 16):
            with self.subTest(decode=count):
                old = self.plan(mixed_scheduler(count))
                self.assertEqual([len(c.token_ids) for c in old.prefills], [128, 64-count])
                self.assertIsNone(graph_key(old.prefills, graph_shapes(config())))
                s = mixed_scheduler(count)
                plan = self.plan(s, 256)
                self.assertEqual(plan.decode, old.decode)
                self.assertEqual([len(c.token_ids) for c in plan.prefills], [128, 128])
                self.assertEqual(graph_key(plan.prefills, graph_shapes(config())), (256, 2))
                self.assertEqual(plan.token_count, count+256)

    def test_device_relay_decode_is_preserved_and_prefill_rotates(self):
        s = mixed_scheduler()
        first = self.plan(s, 512)
        s.submit_decode(first.decode, 0)
        for c in first.prefills:
            s.complete_chunk(c, None)
        next_plan = self.plan(s, 512)
        self.assertIsInstance(next_plan.decode.tasks[0].token_id, DeviceToken)
        self.assertEqual([c.request_id for c in first.prefills], ['p0','p1','p2','p3'])
        self.assertEqual([c.request_id for c in next_plan.prefills], ['p4','p5','p6','p7'])

    def test_no_decode_keeps_existing_coalescing_and_small_batch_never_waits(self):
        s = Scheduler(max_batch=64, max_context=1024, block_size=16, num_blocks=512)
        s.submit(Request('only', tuple(range(512)), 8))
        plan = self.plan(s, 512)
        self.assertEqual([len(c.token_ids) for c in plan.prefills], [128])

    def test_runtime_policy_leaves_persistent_shapes_and_identity_unchanged(self):
        original = config()
        for budget in (0, 128, 256, 512):
            changed = replace(original, mixed_prefill_tokens=budget)
            self.assertEqual(changed.compatibility(), original.compatibility())
            self.assertEqual(graph_shapes(changed), graph_shapes(original))
            self.assertEqual(changed.prefill_capacity, original.prefill_capacity)
        for budget in (-1, 513):
            with self.assertRaises(ValueError):
                replace(original, mixed_prefill_tokens=budget)
        with self.assertRaisesRegex(ValueError, 'independent'):
            ParallelConfig('model', mixed_prefill_tokens=128)

    def test_profile_distinguishes_shape_miss_sampling_and_eligible(self):
        p = SchedulingProfile(config())
        old, new = self.plan(mixed_scheduler()), self.plan(mixed_scheduler(), 256)
        p.record(old, 100)
        p.record(new, 200)
        sampling = replace(new, prefills=tuple(replace(c, sample=True) for c in new.prefills))
        p.record(sampling, 300)
        report = p.report()
        self.assertEqual(report['planning_seconds'], 600/1e9)
        self.assertEqual(report['max_planning_seconds'], 300/1e9)
        self.assertEqual(report['graph_eligible_prefill_rows'], 256)
        self.assertEqual(report['prefill_rows'], 191+256+256)
        self.assertEqual(report['batches'], {
            'decode=1;prefill=191x2;shape_miss': 1,
            'decode=1;prefill=256x2;graph_eligible': 1,
            'decode=1;prefill=256x2;sampling': 1})


if __name__ == '__main__':
    unittest.main()
