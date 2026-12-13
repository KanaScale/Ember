"""A slot-sensitive CPU oracle exercises page reuse and history recomputation."""
import random
import unittest

from ember.scheduling.scheduler import Request, Scheduler
from ember.graphs.init_contract import InitContract, InitResource


class DynamicSchedulingTests(unittest.TestCase):
    def run_workload(self, seed, chunk_size, coalesce_tokens=0, mixed_prefill_tokens=0, batch_token_budget=0):
        rng = random.Random(seed)
        scheduler = Scheduler(max_batch=4, max_context=24, block_size=2, num_blocks=13)
        requests = [Request(str(i), tuple(rng.randrange(1, 90) for _ in range(rng.randrange(1, 10))),
                            rng.randrange(2, 9)) for i in range(12)]
        expected = {}
        def sample(history):
            return (sum((i + 1) * t for i, t in enumerate(history)) % 97) + 1
        for request in requests:
            history = list(request.prompt_tokens)
            tokens = []
            for _ in range(request.max_new_tokens):
                tokens.append(sample(history))
                history.append(tokens[-1])
            expected[request.request_id] = tokens
            scheduler.submit(request)
        physical = {}
        completed = {}
        for turn in range(2000):
            if not scheduler.has_work:
                break
            if chunk_size:
                iteration = scheduler.plan_iteration(token_budget=7, chunk_size=chunk_size,coalesce_tokens=coalesce_tokens,
                                                      mixed_prefill_tokens=mixed_prefill_tokens,
                                                      batch_token_budget=batch_token_budget)
                self.assertGreater(iteration.token_count, 0)
                limit = batch_token_budget or (len(iteration.decode.tasks)+mixed_prefill_tokens if iteration.decode.tasks and mixed_prefill_tokens
                         else 7 if iteration.decode.tasks else max(7,coalesce_tokens))
                self.assertLessEqual(iteration.token_count,limit)
                step, chunks = iteration.decode, iteration.prefills
                copies = iteration.copies
            else:
                step, chunks = scheduler.plan(), ()
                self.assertTrue(step.tasks)
                copies = step.copies
            for copy in copies:
                for offset in range(copy.tokens):
                    physical[copy.destination * 2 + offset] = physical[copy.source * 2 + offset]
            if chunk_size:
                scheduler.complete_copies(copies)
            all_blocks = [b for r in scheduler._active.values() for b in r.blocks]
            self.assertNotIn(0, all_blocks)
            self.assertEqual(sum(bool(n) for n in scheduler.blocks.references[1:]) + scheduler.blocks.free_count, scheduler.blocks.capacity)
            samples = {}
            for task in step.tasks:
                physical[task.write_slot] = task.token_id
                history = [physical[p] for p in task.context_slots]
                if task.sample:
                    samples[task.request_id] = sample(history)
            for request in scheduler.complete(step, samples):
                completed[request.request_id] = request.generated
            for chunk in chunks:
                for slot, token in zip(chunk.write_slots, chunk.token_ids):
                    physical[slot] = token
                history = [physical[p] for p in chunk.past_slots + chunk.write_slots]
                for request in scheduler.complete_chunk(chunk, sample(history) if chunk.sample else None):
                    completed[request.request_id] = request.generated
        self.assertEqual(completed, expected)
        self.assertFalse(scheduler.has_work)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count, scheduler.blocks.capacity)
        return scheduler.preemptions

    def test_recompute_preserves_tokens_and_eventually_drains_under_pressure(self):
        total = 0
        for chunk in (0, 1, 3, 8):
            for seed in range(20):
                with self.subTest(chunk=chunk, seed=seed):
                    total += self.run_workload(seed, chunk)
        self.assertGreater(total, 0)

    def test_coalesced_prefill_preserves_tokens_under_page_pressure(self):
        for seed in range(3):
            self.run_workload(seed,3,coalesce_tokens=12)

    def test_mixed_budget_preserves_tokens_cow_and_page_reuse_under_pressure(self):
        for budget in (3, 6, 12):
            for seed in range(3):
                self.run_workload(seed, 3, coalesce_tokens=12, mixed_prefill_tokens=budget)

    def test_multiple_short_prompts_share_one_token_budget(self):
        scheduler = Scheduler(max_batch=4, max_context=12, block_size=4, num_blocks=8)
        for i in range(4):
            scheduler.submit(Request(str(i), (i*2+1, i*2+2), 4))
        iteration = scheduler.plan_iteration(token_budget=5, chunk_size=4)
        self.assertEqual([len(c.token_ids) for c in iteration.prefills], [2, 2, 1])
        self.assertEqual(iteration.token_count, 5)


class InitializationContractTests(unittest.TestCase):
    def test_dependencies_and_backend_revision_are_part_of_contract(self):
        with self.assertRaisesRegex(ValueError, 'dependency order'):
            InitContract('backend', 1, (InitResource('state', 'reset', ('workspace',)),))
        a = InitContract('backend', 1, (InitResource('workspace', 'rebuild'),))
        b = InitContract('backend', 2, a.resources)
        self.assertNotEqual(a.identity(), b.identity())


if __name__ == '__main__':
    unittest.main()
