import unittest

from ember.kv_cache import BlockAllocator, CacheGeometry
from ember.scheduler import Request, Scheduler


class BlockAllocatorTests(unittest.TestCase):
    def test_reserve_and_recycle_without_using_padding_block(self):
        allocator = BlockAllocator(4)
        first = allocator.reserve("first", 2)
        self.assertEqual(first, (1, 2))
        self.assertIsNone(allocator.reserve("second", 2))
        allocator.release("first")
        self.assertEqual(allocator.reserve("second", 3), (3, 1, 2))
        self.assertNotIn(0, allocator.blocks_for("second"))

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            CacheGeometry(1, 1, 16, 2, 64)


class SchedulerTests(unittest.TestCase):
    def test_prefill_decode_and_block_reuse(self):
        scheduler = Scheduler(max_batch=2, max_context=8, block_size=2, num_blocks=5)
        a = Request("a", (10, 11), max_new_tokens=2)
        b = Request("b", (20,), max_new_tokens=1)
        scheduler.submit(a)
        scheduler.submit(b)

        first = scheduler.plan()
        self.assertEqual([task.request_id for task in first.tasks], ["a", "b"])
        self.assertFalse(first.tasks[0].sample)
        self.assertTrue(first.tasks[1].sample)
        self.assertEqual(first.tasks[0].write_slot, 2)
        self.assertEqual(first.tasks[1].write_slot, 6)
        done = scheduler.complete(first, {"b": 99})
        self.assertEqual([r.request_id for r in done], ["b"])

        second = scheduler.plan()
        self.assertEqual(second.tasks[0].context_slots, (2, 3))
        self.assertTrue(second.tasks[0].sample)
        scheduler.complete(second, {"a": 12})
        third = scheduler.plan()
        self.assertEqual(third.tasks[0].context_slots, (2, 3, 4))
        self.assertEqual(third.tasks[0].token_id, 12)
        done = scheduler.complete(third, {"a": 13})
        self.assertEqual(done[0].generated, [12, 13])
        self.assertFalse(scheduler.has_work)
        self.assertEqual(scheduler.blocks.free_count, 4)
        with self.assertRaises(KeyError):
            scheduler.get("a")

    def test_fifo_waiting_request_admitted_after_release(self):
        scheduler = Scheduler(max_batch=2, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1, 2, 3, 4), 1))
        scheduler.submit(Request("b", (5, 6, 7, 8), 1))
        first = scheduler.plan()
        self.assertEqual([task.request_id for task in first.tasks], ["a"])
        for index in range(4):
            plan = first if index == 0 else scheduler.plan()
            scheduler.complete(plan, {"a": 9} if index == 3 else {})
        self.assertEqual(scheduler.plan().tasks[0].request_id, "b")

    def test_admission_bounds(self):
        scheduler = Scheduler(max_batch=1, max_context=3, block_size=2, num_blocks=2)
        with self.assertRaisesRegex(ValueError, "max_context"):
            scheduler.submit(Request("long", (1, 2, 3), 2))
        with self.assertRaisesRegex(ValueError, "never fit"):
            scheduler.submit(Request("large", (1, 2, 3), 1))
        scheduler.submit(Request("ok", (1,), 1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            scheduler.submit(Request("ok", (1,), 1))

    def test_eos_releases_blocks(self):
        scheduler = Scheduler(max_batch=1, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1,), 4, eos_token_id=2))
        plan = scheduler.plan()
        done = scheduler.complete(plan, {"a": 2})
        self.assertTrue(done[0].finished)
        self.assertEqual(done[0].generated, [2])
        self.assertEqual(scheduler.blocks.free_count, 3)

    def test_full_prefill_crosses_blocks_then_continues_decode(self):
        scheduler = Scheduler(max_batch=1, max_context=8, block_size=2, num_blocks=5)
        scheduler.submit(Request("a", (10, 11, 12), 3))
        self.assertEqual(scheduler.plan().tasks[0].position, 0)
        self.assertEqual(scheduler.full_prefill_slots("a"), (2, 3, 4))
        self.assertEqual(scheduler.complete_full_prefill("a", 13), [])
        step = scheduler.plan()
        self.assertEqual(step.tasks[0].position, 3)
        self.assertEqual(step.tasks[0].token_id, 13)
        self.assertEqual(step.tasks[0].context_slots, (2, 3, 4, 5))
        scheduler.complete(step, {"a": 14})
        done = scheduler.complete(scheduler.plan(), {"a": 15})
        self.assertEqual(done[0].generated, [13, 14, 15])
        self.assertEqual(scheduler.blocks.free_count, 4)

    def test_full_prefill_can_finish_on_first_token(self):
        scheduler = Scheduler(max_batch=1, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1, 2, 3), 4, eos_token_id=9))
        scheduler.plan()
        done = scheduler.complete_full_prefill("a", 9)
        self.assertEqual(done[0].generated, [9])
        self.assertFalse(scheduler.has_work)
        self.assertEqual(scheduler.blocks.free_count, 3)


if __name__ == "__main__":
    unittest.main()
