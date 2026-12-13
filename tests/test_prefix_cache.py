import unittest

from ember.scheduling.scheduler import Request, Scheduler


class PrefixOwnershipTests(unittest.TestCase):
    def test_active_partial_prefix_refresh_retains_copy_pins(self):
        scheduler = Scheduler(max_batch=2, max_context=16, block_size=4, num_blocks=12)
        scheduler.submit(Request('leader', (1,2,3,4,5,6,7), 2))
        scheduler.submit(Request('follower', (1,2,3,4,5,6,7,8,9), 1))
        first = scheduler.plan_iteration(token_budget=7,chunk_size=7)
        self.assertEqual(len(scheduler._active),2)
        scheduler.complete_chunk(first.prefills[0],10)
        plan = scheduler.plan_iteration(token_budget=8,chunk_size=8)
        self.assertEqual(plan.prefills[0].start,7)
        self.assertEqual(len(plan.copies),2)
        self.assertEqual(plan.copies[0].source,plan.copies[1].source)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.references[plan.copies[0].source],2)
        scheduler.complete_copies(plan.copies)
        scheduler.complete(plan.decode,{'leader':11})
        scheduler.complete_chunk(plan.prefills[0],12)
        scheduler.prefix.clear()
        self.assertEqual(sum(scheduler.blocks.references),0)

    def test_refresh_preserves_causal_kv_under_pressure_and_divergence(self):
        from ember.cache.kv_residency import KVResidencyTracker
        scheduler = Scheduler(max_batch=4,max_context=20,block_size=4,num_blocks=7)
        tracker=KVResidencyTracker(2)
        scheduler.blocks.configure_residency(tracker)
        prompts=[(1,2,3,4,5,6,7,8,9), (1,2,3,4,5,6,7,80,90),
                 (1,2,3,4,5,6,7,8,9), (20,21,22,23,24,25,26,27,28)]
        for i,prompt in enumerate(prompts):scheduler.submit(Request(str(i),prompt,3))
        physical={};mapped={0};done=[]
        for _ in range(100):
            if not scheduler.has_work:break
            plan=scheduler.plan_iteration(token_budget=7,chunk_size=5)
            delta=tracker.take()
            if delta:
                mapped.difference_update(delta['release']);mapped.update(delta['commit'])
            for copy in plan.copies:
                self.assertIn(copy.source//2,mapped);self.assertIn(copy.destination//2,mapped)
                for offset in range(copy.tokens):
                    physical[copy.destination*4+offset]=physical[copy.source*4+offset]
            scheduler.complete_copies(plan.copies)
            samples={}
            for task in plan.decode.tasks:
                physical[task.write_slot]=task.token_id
                r=scheduler.get(task.request_id)
                self.assertEqual(tuple(physical[s] for s in task.context_slots),
                                 (r.prompt_tokens+tuple(r.generated))[:task.position+1])
                if task.sample:samples[task.request_id]=100+len(r.generated)
            done.extend(scheduler.complete(plan.decode,samples))
            for chunk in plan.prefills:
                r=scheduler.get(chunk.request_id)
                self.assertEqual(tuple(physical[s] for s in chunk.past_slots),
                                 (r.prompt_tokens+tuple(r.generated))[:chunk.start])
                for slot,token in zip(chunk.write_slots,chunk.token_ids):
                    self.assertIn((slot//4)//2,mapped);physical[slot]=token
                done.extend(scheduler.complete_chunk(chunk,100 if chunk.sample else None))
        self.assertFalse(scheduler.has_work)
        self.assertEqual(len(done),4)
        self.assertTrue(all(r.generated==[100,101,102] for r in done))
        scheduler.prefix.clear()
        self.assertEqual(sum(scheduler.blocks.references),0)
        self.assertGreater(scheduler.preemptions,0)

    def test_same_batch_completed_prefix_avoids_recomputation(self):
        scheduler=Scheduler(max_batch=4,max_context=40,block_size=4,num_blocks=40)
        for i in range(4):scheduler.submit(Request(str(i),tuple(range(32)),1))
        processed=0
        while scheduler.has_work:
            plan=scheduler.plan_iteration(token_budget=12,chunk_size=8)
            scheduler.complete_copies(plan.copies)
            for chunk in plan.prefills:
                processed+=len(chunk.token_ids)
                scheduler.complete_chunk(chunk,99 if chunk.sample else None)
        self.assertEqual(processed,32+3)  # One producer; each follower runs its final token.
        self.assertEqual(processed+scheduler.prefix.hit_tokens,128)
        scheduler.prefix.clear()
        self.assertEqual(scheduler.blocks.free_count,39)

    def test_inflight_dedup_keeps_distinct_prefixes_parallel(self):
        scheduler=Scheduler(max_batch=4,max_context=40,block_size=4,num_blocks=40)
        for name,prompt in [('a',tuple(range(24))),('a-copy',tuple(range(24))),
                            ('b',tuple(range(100,124))),('b-copy',tuple(range(100,124)))]:
            scheduler.submit(Request(name,prompt,1))
        plan=scheduler.plan_iteration(token_budget=32,chunk_size=8)
        self.assertEqual([c.request_id for c in plan.prefills],['a','b'])
        self.assertEqual([c.start for c in plan.prefills],[0,0])
        # Waiting consumers have not acquired any uncompleted producer pages.
        self.assertNotEqual(scheduler.get('a').blocks[0],scheduler.get('a-copy').blocks[0])
        for c in plan.prefills:scheduler.complete_chunk(c,None)
        next_plan=scheduler.plan_iteration(token_budget=32,chunk_size=8)
        self.assertEqual(len(next_plan.prefills),2)
        self.assertTrue(all(c.start==8 for c in next_plan.prefills))
        self.assertEqual(scheduler.get('a').blocks[:2],scheduler.get('a-copy').blocks[:2])

    def test_pending_key_distinguishes_completed_context_and_divergent_tokens(self):
        scheduler=Scheduler(max_batch=3,max_context=24,block_size=4,num_blocks=24)
        prompts=[(1,2,3,4,5,6,7,8), (1,2,3,4,5,6,70,80), (9,2,3,4,5,6,7,8)]
        for i,prompt in enumerate(prompts):scheduler.submit(Request(str(i),prompt,1))
        plan=scheduler.plan_iteration(token_budget=12,chunk_size=4)
        # a and b share the first window; c has different causal content.
        self.assertEqual([c.request_id for c in plan.prefills],['0','2'])
        for c in plan.prefills:scheduler.complete_chunk(c,None)
        plan=scheduler.plan_iteration(token_budget=12,chunk_size=4)
        # Different tokens (b), and same next tokens with different past (c),
        # must both execute rather than consuming a's promised computation.
        self.assertEqual({c.request_id for c in plan.prefills},{'0','1','2'})

    def test_unpublished_partial_chunks_do_not_block_consumers(self):
        scheduler=Scheduler(max_batch=4,max_context=24,block_size=4,num_blocks=24)
        for i in range(4):scheduler.submit(Request(str(i),tuple(range(17)),1))
        first=scheduler.plan_iteration(token_budget=12,chunk_size=3)
        self.assertEqual(len(first.prefills),4)
        for c in first.prefills:scheduler.complete_chunk(c,None)
        done=[]
        for _ in range(20):
            if not scheduler.has_work:break
            plan=scheduler.plan_iteration(token_budget=12,chunk_size=3)
            self.assertTrue(plan.prefills)
            scheduler.complete_copies(plan.copies)
            for c in plan.prefills:
                done.extend(scheduler.complete_chunk(c,100+int(c.request_id) if c.sample else None))
        self.assertFalse(scheduler.has_work)
        self.assertEqual({r.request_id:r.generated for r in done},
                         {str(i):[100+i] for i in range(4)})
        scheduler.prefix.clear()
        self.assertEqual(sum(scheduler.blocks.references),0)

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
