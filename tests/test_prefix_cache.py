import unittest

from ember.scheduler import Request, Scheduler


class PrefixOwnershipTests(unittest.TestCase):
    def test_partial_prefix_forks_copy_pins_and_eviction(self):
        scheduler = Scheduler(max_batch=3, max_context=16, block_size=4, num_blocks=10)
        scheduler.submit(Request('seed', (1, 2, 3, 4, 5), 1))
        first = scheduler.plan_iteration(token_budget=8, chunk_size=8)
        chunk = first.prefills[0]
        original = chunk.write_slots
        physical = dict(zip(original, chunk.token_ids))
        scheduler.complete_chunk(chunk, 9)
        scheduler.submit(Request('left', (1, 2, 3, 4, 5, 6, 7), 1))
        scheduler.submit(Request('right', (1, 2, 3, 4, 5, 8), 1))
        plan = scheduler.plan_iteration(token_budget=8, chunk_size=8)
        self.assertEqual([c.start for c in plan.prefills], [5, 5])
        self.assertEqual(len(plan.copies), 2)
        self.assertEqual(plan.copies[0].source, plan.copies[1].source)
        self.assertNotEqual(plan.copies[0].destination, plan.copies[1].destination)
        scheduler.prefix.clear()
        source = plan.copies[0].source
        self.assertEqual(scheduler.blocks.references[source], 2)  # GPU copy pins.
        self.assertNotIn(source, scheduler.blocks._free)
        for copy in plan.copies:
            for offset in range(copy.tokens):
                physical[copy.destination * 4 + offset] = physical[copy.source * 4 + offset]
        scheduler.complete_copies(plan.copies)
        for c in plan.prefills:
            physical.update(zip(c.write_slots, c.token_ids))
            expected = (1, 2, 3, 4, 5, 6, 7) if c.request_id == 'left' else (1, 2, 3, 4, 5, 8)
            self.assertEqual(tuple(physical[s] for s in c.past_slots + c.write_slots), expected)
            scheduler.complete_chunk(c, 9)
        self.assertEqual(tuple(physical[s] for s in original), (1, 2, 3, 4, 5))
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, 9)
        self.assertEqual(sum(scheduler.blocks.references), 0)

    def test_identical_prompt_keeps_last_token_and_different_prefix_misses(self):
        scheduler = Scheduler(max_batch=2, max_context=16, block_size=4, num_blocks=8)
        scheduler.submit(Request('seed', (1, 2, 3, 4), 1))
        plan = scheduler.plan_iteration(token_budget=8, chunk_size=8)
        scheduler.complete_chunk(plan.prefills[0], 9)
        scheduler.submit(Request('hit', (1, 2, 3, 4), 1))
        scheduler.submit(Request('miss', (9, 2, 3, 4), 1))
        plan = scheduler.plan_iteration(token_budget=8, chunk_size=8)
        self.assertEqual({c.request_id: c.start for c in plan.prefills}, {'hit': 3, 'miss': 0})
        self.assertEqual(scheduler.prefix.hit_tokens, 3)
