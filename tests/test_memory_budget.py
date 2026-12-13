import unittest

from ember.cache.capacity_plan import physical_kv_budget
from ember.cache.kv_page_pool import PackedFreePages
from ember.cache.kv_residency import KVResidencyTracker
from ember.scheduling.scheduler import Scheduler, Request
from ember.distributed.config import ParallelConfig


class MemoryBudgetTests(unittest.TestCase):
    def test_physical_limit_uses_the_most_occupied_rank(self):
        plans=[{'group_bytes':32,'virtual_bytes':3200}]*2
        snapshots=[{'total_bytes':2000,'device_used_bytes':1000,'kv_resident_bytes':32},
                   {'total_bytes':2000,'device_used_bytes':1100,'kv_resident_bytes':32}]
        plan=physical_kv_budget(plans,snapshots,1500)
        self.assertEqual(plan['kv_group_limit'],13)
        self.assertEqual(plan['rank_non_kv_bytes'],[968,1068])
        with self.assertRaises(ValueError):physical_kv_budget(plans,snapshots,1080)

    def test_large_virtual_pool_cannot_overcommit_physical_groups(self):
        import random
        pool=PackedFreePages(101,8,3);owned=set();rng=random.Random(19)
        for _ in range(2000):
            if len(pool) and (not owned or rng.random()<.6):
                page=pool.popleft();self.assertNotIn(page,owned);owned.add(page)
            else:
                page=rng.choice(sorted(owned));owned.remove(page);pool.append(page)
            groups={0}|{p//8 for p in owned}
            self.assertLessEqual(len(groups),3)
            self.assertEqual(pool.live_groups,len(groups))
            expected=sum(1 for p in range(1,101) if p not in owned and p//8 in groups)
            self.assertEqual(pool.free_live,expected)
            self.assertEqual(len(pool),min(100-len(owned),expected+(3-len(groups))*8))

    def scheduler(self, groups=2):
        s=Scheduler(max_batch=4,max_context=32,block_size=4,num_blocks=129)
        s.configure_budget(KVResidencyTracker(4),groups)
        return s

    def test_admission_waits_instead_of_preempting_and_recomputing(self):
        s=self.scheduler();done=[]
        for i in range(3):s.submit(Request(str(i),tuple(range(i*100,i*100+20)),2))
        physical={}
        for _ in range(100):
            if not s.has_work:break
            plan=s.plan_iteration(token_budget=8,chunk_size=4)
            self.assertTrue(plan.token_count)
            self.assertLessEqual(s.blocks._free.live_groups,2)
            for copy in plan.copies:
                for j in range(copy.tokens):physical[copy.destination*4+j]=physical[copy.source*4+j]
            s.complete_copies(plan.copies)
            samples={}
            for task in plan.decode.tasks:
                r=s.get(task.request_id);physical[task.write_slot]=task.token_id
                self.assertEqual(tuple(physical[x] for x in task.context_slots),
                                 (r.prompt_tokens+tuple(r.generated))[:task.position+1])
                if task.sample:samples[task.request_id]=77
            done.extend(s.complete(plan.decode,samples))
            for c in plan.prefills:
                r=s.get(c.request_id)
                self.assertEqual(tuple(physical[x] for x in c.past_slots),r.prompt_tokens[:c.start])
                physical.update(zip(c.write_slots,c.token_ids))
                done.extend(s.complete_chunk(c,77 if c.sample else None))
        self.assertFalse(s.has_work);self.assertEqual(len(done),3)
        self.assertEqual(s.preemptions,0);self.assertGreater(s.admission_deferrals,0)
        self.assertGreater(s.prefix.reclaimed_groups,0)
        s.prefix.clear();self.assertEqual(sum(s.blocks.references),0)

    def test_admission_credits_completed_shared_full_pages(self):
        s=self.scheduler(3);prompt=tuple(range(20))
        s.submit(Request('a',prompt,2))
        plan=s.plan_iteration(token_budget=16,chunk_size=16)
        s.complete_chunk(plan.prefills[0],None)
        s.submit(Request('b',prompt,2));s._admit()
        self.assertTrue(s.is_active('b'))
        self.assertEqual(s.get('b').processed,16)
        self.assertEqual(s.get('a').blocks[:4],s.get('b').blocks[:4])

    def test_group_reclaim_respects_active_pages_and_copy_pins(self):
        s=self.scheduler(3);a=s.blocks
        pages=a.reserve('seed',9)
        for page in pages:s.prefix.publish((page,100,101,102),(page,))
        a.retain(4)  # An outstanding copy's source pin in group 1.
        a.release('seed')
        self.assertTrue(s.prefix.evict_physical_group())
        self.assertEqual(a.residency.counts[2],0)
        self.assertGreater(a.residency.counts[1],0)
        self.assertFalse(s.prefix.evict_physical_group())
        a.drop(4)
        self.assertTrue(s.prefix.evict_physical_group())
        self.assertEqual(a._free.live_groups,1)
        self.assertTrue(s.prefix.match((1,100,101,102,9))[0])

    def test_oversize_request_fails_before_admission(self):
        s=self.scheduler()
        with self.assertRaisesRegex(ValueError,'physical KV budget'):
            s.submit(Request('too-large',tuple(range(28)),2))
        self.assertFalse(s.has_work)

    def test_group_reclaim_counts_unpublished_request_pages(self):
        s=self.scheduler(3);a=s.blocks
        a.reserve('seed',8)
        for page in (5,8):s.prefix.publish((page,100,101,102),(page,))
        a.retain(4)  # Active KV not represented by any prefix node.
        a.release('seed')
        self.assertTrue(s.prefix.evict_physical_group())
        self.assertEqual(a.residency.counts[2],0)
        self.assertFalse(s.prefix.evict_physical_group())
        self.assertEqual(s.prefix.evictions,1)
        a.drop(4)
        self.assertTrue(s.prefix.evict_physical_group())

    def test_reclaim_frees_a_slab_without_discarding_pinned_group_prefixes(self):
        import copy
        s=self.scheduler(3);a=s.blocks
        pages=a.reserve('seed',8)
        for page in (4,5,8):s.prefix.publish((page,100,101,102),(page,))
        a.retain(4);a.release('seed')
        lru=copy.deepcopy(s.prefix)
        while lru.allocator._free.live_groups>2:lru.evict_one()
        s.prefix.reclaim_to_groups(2)
        self.assertEqual(s.prefix.evictions,1)
        self.assertEqual(lru.evictions,3)
        self.assertEqual(s.blocks._free.live_groups,2)
        self.assertEqual(s.prefix.match((5,100,101,102,9))[0],4)

    def test_budget_is_explicit_and_persistent(self):
        self.assertNotIn('device_memory_budget_mib',ParallelConfig('model').compatibility())
        with self.assertRaises(ValueError):ParallelConfig('model',device_memory_budget_mib=100)
        c=ParallelConfig('model',elastic_kv=True,decode_fastpath=True,device_memory_budget_mib=20000)
        self.assertEqual(c.compatibility()['device_memory_budget_mib'],20000)
