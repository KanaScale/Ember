import unittest

from ember.cache.kv_cache import BlockAllocator, CacheGeometry
from ember.scheduling.scheduler import Request, Scheduler, StepPlan, next_chunk_request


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
    def test_paged_context_preserves_allocation_cow_eos_and_wire_metadata(self):
        import pickle
        from types import SimpleNamespace
        from ember.execution.execution_plan import DecodeExecutionPlan
        dense=Scheduler(max_batch=2,max_context=64,block_size=4,num_blocks=24)
        paged=Scheduler(max_batch=2,max_context=64,block_size=4,num_blocks=24,paged_context=True)
        execution=object.__new__(DecodeExecutionPlan)
        execution.cache=SimpleNamespace(geometry=SimpleNamespace(block_size=4))
        entry=SimpleNamespace(batch=4)
        for cycle in range(2):
            for scheduler in (dense,paged):
                for key in ('a','b'):
                    scheduler.submit(Request(key,tuple(range(17)),5,eos_token_id=99))
            while dense.has_work:
                a,b=dense.plan(),paged.plan()
                self.assertEqual(a.copies,b.copies)
                self.assertEqual(execution._attention_metadata(entry,a),execution._attention_metadata(entry,b))
                for x,y in zip(a.tasks,b.tasks):
                    self.assertEqual((x.write_slot,x.context_length,x.token_id),(y.write_slot,y.context_length,y.token_id))
                    self.assertEqual(y.context_slots,())
                    self.assertEqual(y.context_blocks,tuple(v//4 for v in x.context_slots[::4]))
                self.assertEqual(pickle.loads(pickle.dumps(b)),b)
                sampled={t.request_id:99 if t.position==19 else 18 for t in a.tasks if t.sample}
                self.assertEqual([q.request_id for q in dense.complete(a,sampled)],
                                 [q.request_id for q in paged.complete(b,sampled)])
            self.assertEqual(dense.cow_copies,paged.cow_copies)
            self.assertEqual(dense.blocks.free_count,paged.blocks.free_count)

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
        self.assertEqual(first.tasks[1].write_slot, 4)
        done = scheduler.complete(first, {"b": 99})
        self.assertEqual([r.request_id for r in done], ["b"])

        second = scheduler.plan()
        self.assertEqual(second.tasks[0].context_slots, (2, 3))
        self.assertTrue(second.tasks[0].sample)
        scheduler.complete(second, {"a": 12})
        third = scheduler.plan()
        self.assertEqual(third.tasks[0].context_slots, (2, 3, 6))
        self.assertEqual(third.tasks[0].token_id, 12)
        done = scheduler.complete(third, {"a": 13})
        self.assertEqual(done[0].generated, [12, 13])
        self.assertFalse(scheduler.has_work)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 4)
        with self.assertRaises(KeyError):
            scheduler.get("a")

    def test_dynamic_admission_does_not_reserve_maximum_output(self):
        scheduler = Scheduler(max_batch=2, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1, 2, 3, 4), 1))
        scheduler.submit(Request("b", (5, 6, 7, 8), 1))
        first = scheduler.plan()
        self.assertEqual([task.request_id for task in first.tasks], ["a", "b"])
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 1)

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
        scheduler.prefix.clear()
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
        self.assertEqual(step.tasks[0].context_slots, (2, 3, 6, 7))
        scheduler.complete(step, {"a": 14})
        done = scheduler.complete(scheduler.plan(), {"a": 15})
        self.assertEqual(done[0].generated, [13, 14, 15])
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 4)

    def test_full_prefill_can_finish_on_first_token(self):
        scheduler = Scheduler(max_batch=1, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1, 2, 3), 4, eos_token_id=9))
        scheduler.plan()
        scheduler.full_prefill_slots("a")
        done = scheduler.complete_full_prefill("a", 9)
        self.assertEqual(done[0].generated, [9])
        self.assertFalse(scheduler.has_work)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 3)

    def test_chunk_prefill_crosses_pages_and_continues_decode(self):
        scheduler = Scheduler(max_batch=1, max_context=10, block_size=2, num_blocks=6)
        scheduler.submit(Request("a", (10, 11, 12, 13, 14), 3))
        scheduler.plan()
        first = scheduler.plan_chunk("a", 2)
        self.assertEqual((first.token_ids, first.write_slots, first.past_slots),
                         ((10, 11), (2, 3), ()))
        self.assertFalse(first.sample)
        self.assertEqual(scheduler.complete_chunk(first, None), [])
        second = scheduler.plan_chunk("a", 2)
        self.assertEqual((second.token_ids, second.write_slots, second.past_slots),
                         ((12, 13), (4, 5), (2, 3)))
        scheduler.complete_chunk(second, None)
        final = scheduler.plan_chunk("a", 2)
        self.assertEqual((final.token_ids, final.write_slots, final.past_slots),
                         ((14,), (6,), (2, 3, 4, 5)))
        self.assertTrue(final.sample)
        self.assertEqual(scheduler.complete_chunk(final, 20), [])
        decode = scheduler.plan()
        self.assertEqual(decode.tasks[0].position, 5)
        self.assertEqual(decode.tasks[0].token_id, 20)
        scheduler.complete(decode, {"a": 21})
        done = scheduler.complete(scheduler.plan(), {"a": 22})
        self.assertEqual(done[0].generated, [20, 21, 22])
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 5)

    def test_chunk_prefill_requires_final_sample_and_finishes_on_eos(self):
        scheduler = Scheduler(max_batch=1, max_context=8, block_size=2, num_blocks=4)
        scheduler.submit(Request("a", (1, 2, 3), 4, eos_token_id=9))
        scheduler.plan()
        with self.assertRaises(ValueError):
            scheduler.plan_chunk("a", 0)
        first = scheduler.plan_chunk("a", 2)
        with self.assertRaises(ValueError):
            scheduler.complete_chunk(first, 5)
        scheduler.complete_chunk(first, None)
        final = scheduler.plan_chunk("a", 2)
        with self.assertRaises(ValueError):
            scheduler.complete_chunk(final, None)
        done = scheduler.complete_chunk(final, 9)
        self.assertEqual(done[0].generated, [9])
        self.assertFalse(scheduler.has_work)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 3)

    def test_chunk_prefill_rotates_across_active_requests(self):
        ids = ["a", "b", "c"]
        self.assertEqual(next_chunk_request(ids, None), "a")
        self.assertEqual(next_chunk_request(ids, "a"), "b")
        self.assertEqual(next_chunk_request(ids, "b"), "c")
        self.assertEqual(next_chunk_request(ids, "c"), "a")
        self.assertEqual(next_chunk_request(["a", "c"], "b"), "a")

    def test_decode_can_advance_while_another_prompt_is_chunking(self):
        scheduler = Scheduler(max_batch=2, max_context=10, block_size=2, num_blocks=8)
        scheduler.submit(Request("short", (1, 2), 3))
        scheduler.submit(Request("long", (3, 4, 5, 6, 7), 2))
        scheduler.plan()
        scheduler.complete_chunk(scheduler.plan_chunk("short", 2), 8)
        scheduler.complete_chunk(scheduler.plan_chunk("long", 2), None)
        mixed = scheduler.plan()
        self.assertEqual([task.request_id for task in mixed.tasks], ["short", "long"])
        decode_only = StepPlan(tuple(
            task for task in mixed.tasks if task.request_id == "short"
        ))
        scheduler.complete(decode_only, {"short": 9})
        self.assertEqual(scheduler.get("short").processed, 3)
        self.assertEqual(scheduler.get("long").processed, 2)


if __name__ == "__main__":
    unittest.main()
