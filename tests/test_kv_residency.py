import json
import unittest
from ember.cache.kv_residency import KVResidencyPlan, KVResidencyTracker
from ember.cache.kv_cache import BlockAllocator
from ember.scheduling.scheduler import Scheduler, Request
from ember.distributed.config import ParallelConfig


class KVResidencyTests(unittest.TestCase):
    def test_physical_lookahead_does_not_allocate_and_obeys_budget(self):
        from ember.cache.kv_page_pool import PackedFreePages
        p=PackedFreePages(101,8,max_groups=3)
        before=(p.free.copy(),p.count,p.partial,p.empty,p.live_groups)
        self.assertEqual(p.lookahead_groups(7),())
        self.assertEqual(p.lookahead_groups(8),(1,))
        self.assertEqual(p.lookahead_groups(100),(1,2))
        self.assertEqual((p.free,p.count,p.partial,p.empty,p.live_groups),before)
        self.assertEqual(tuple(p.popleft() for _ in range(8)),tuple(range(1,9)))
        self.assertEqual(p.lookahead_groups(100),(2,))

    def test_live_pages_evict_spares_before_exceeding_physical_budget(self):
        t=KVResidencyTracker(4);t.group_limit=3
        t.reserve((3,4));self.assertEqual(t.take(),{'commit':[3,4],'release':[]})
        t.retain(4);t.retain(8)
        self.assertEqual(t.take(),{'commit':[1,2],'release':[3,4]})
        self.assertEqual(t.mapped,{0,1,2});self.assertEqual(t.reserved,set())

    def test_reserved_backing_is_reused_and_released_without_page_references(self):
        tracker=KVResidencyTracker(4)
        tracker.reserve((1,2))
        self.assertEqual(tracker.take(),{'commit':[1,2],'release':[]})
        self.assertEqual(tracker.counts,{})
        tracker.retain(4);self.assertIsNone(tracker.take())
        tracker.reserve(())
        self.assertEqual(tracker.take(),{'commit':[],'release':[2]})
        tracker.drop(4)
        self.assertEqual(tracker.take(),{'commit':[],'release':[1]})
        self.assertEqual(tracker.mapped,{0})

    def test_lookahead_keeps_logical_plan_and_mapping_budget_across_turnover(self):
        pair=[Scheduler(max_batch=2,max_context=96,block_size=4,num_blocks=65) for _ in range(2)]
        trackers=[KVResidencyTracker(8) for _ in pair]
        for s,t in zip(pair,trackers):s.configure_budget(t,4)
        for cycle in range(3):
            for s in pair:
                s.submit(Request('a',tuple(range(17)),20,eos_token_id=999))
                s.submit(Request('b',tuple(range(17)),20,eos_token_id=999))
            while pair[0].has_work:
                plans=[s.plan_iteration(token_budget=10,chunk_size=8) for s in pair]
                self.assertEqual(plans[0],plans[1])
                if any(c.sample for c in plans[1].prefills):
                    trackers[1].reserve(pair[1].decode_lookahead_groups())
                for t in trackers:t.take();self.assertLessEqual(len(t.mapped),4)
                for s,plan in zip(pair,plans):
                    if plan.decode.tasks:s.complete(plan.decode,{t.request_id:999 if t.position>=25 else 18 for t in plan.decode.tasks if t.sample})
                    for c in plan.prefills:s.complete_chunk(c,18 if c.sample else None)
            trackers[1].reserve(())
            for s,t in zip(pair,trackers):
                s.prefix.clear();t.take();self.assertEqual(t.mapped,{0})

    def test_packing_reuses_live_group_before_opening_empty_group(self):
        blocks=BlockAllocator(13)
        tracker=KVResidencyTracker(4);blocks.configure_residency(tracker)
        blocks.reserve('all',11)
        # Keep one page in group 2, release group 1 completely, fill group 0.
        blocks.attach('live',(1,2,3,8))
        blocks.release('all');tracker.take()
        self.assertEqual(blocks.reserve('new',2),(9,10))
        self.assertIsNone(tracker.take())
        blocks.release('new');blocks.release('live')
        self.assertEqual(blocks.free_count,12)
        self.assertEqual(set(blocks.reserve('tail',12)),set(range(1,13)))

    def test_packing_never_reuses_a_cow_copy_source_pin(self):
        blocks=BlockAllocator(10)
        blocks.configure_residency(KVResidencyTracker(4))
        blocks.reserve('first',1);blocks.attach('fork',(1,))
        source,destination=blocks.copy_on_write('fork',0)
        blocks.release('first')
        self.assertNotIn(source,blocks._free)
        self.assertEqual(blocks.reserve('next',1),(3,))
        blocks.drop(source)
        self.assertEqual(blocks.reserve('reuse',1),(1,))
        self.assertNotEqual(destination,source)

    def test_packed_pool_matches_free_set_through_random_turnover(self):
        import random
        from ember.cache.kv_page_pool import PackedFreePages
        rng=random.Random(17);pool=PackedFreePages(101,8)
        free=set(range(1,101));owned=set()
        for _ in range(1000):
            if free and (not owned or rng.random()<.6):
                page=pool.popleft();self.assertIn(page,free)
                free.remove(page);owned.add(page)
            else:
                page=rng.choice(sorted(owned));pool.append(page)
                owned.remove(page);free.add(page)
            self.assertEqual(len(pool),len(free))
            self.assertEqual({p for p in range(101) if p in pool},free)

    def test_contiguous_slabs_and_virtual_capacity(self):
        p = KVResidencyPlan(64,4993,8192,2*1024*1024)
        self.assertEqual(p.blocks_per_group,32)
        self.assertEqual(p.groups,157)
        self.assertEqual(p.group_bytes,32*1024**2)
        self.assertEqual(p.virtual_bytes,5024*1024**2)
        self.assertEqual(p.description(),json.loads(json.dumps(p.description())))

    def test_shared_group_last_reference_reclaims_and_can_regrow(self):
        blocks=BlockAllocator(12)
        tracker=blocks.residency=KVResidencyTracker(4)
        self.assertEqual(blocks.reserve('first',5),(1,2,3,4,5))
        self.assertEqual(tracker.take(),{'commit':[1],'release':[]})
        blocks.attach('shared',(4,))
        blocks.release('first')
        self.assertIsNone(tracker.take())
        blocks.release('shared')
        self.assertEqual(tracker.take(),{'commit':[],'release':[1]})
        blocks.reserve('next',5)  # FIFO free list crosses groups 1 and 2.
        self.assertEqual(tracker.take(),{'commit':[1,2],'release':[]})
        blocks.release('next')
        self.assertEqual(tracker.take(),{'commit':[],'release':[1,2]})

    def test_cow_source_pin_outlives_request_and_prefix(self):
        blocks=BlockAllocator(8)
        tracker=blocks.residency=KVResidencyTracker(1)
        blocks.reserve('original',1)
        blocks.attach('fork',(1,))
        tracker.take()
        source,destination=blocks.copy_on_write('fork',0)
        self.assertEqual(tracker.take(),{'commit':[destination],'release':[]})
        blocks.release('original')
        self.assertIsNone(tracker.take())
        blocks.drop(source)  # Only after the GPU copy completes.
        self.assertEqual(tracker.take(),{'commit':[],'release':[source]})

    def test_prefix_survives_request_and_is_reclaimed_on_evict(self):
        scheduler=Scheduler(max_batch=2,max_context=16,block_size=4,num_blocks=12)
        tracker=scheduler.blocks.residency=KVResidencyTracker(1)
        scheduler.submit(Request('seed',(1,2,3,4,5),1))
        chunk=scheduler.plan_iteration(token_budget=8,chunk_size=8).prefills[0]
        self.assertEqual(tracker.take(),{'commit':[1,2],'release':[]})
        scheduler.complete_chunk(chunk,9)
        self.assertIsNone(tracker.take())
        scheduler.prefix.clear()
        self.assertEqual(tracker.take(),{'commit':[],'release':[1,2]})

    def test_transient_references_do_not_cause_mapping_churn(self):
        tracker=KVResidencyTracker(8)
        tracker.retain(16);tracker.drop(16)
        self.assertIsNone(tracker.take())
        tracker.retain(16);tracker.take()
        tracker.drop(16);tracker.retain(17)
        self.assertIsNone(tracker.take())

    def test_opt_in_and_archive_identity(self):
        self.assertNotIn('elastic_kv',ParallelConfig('model').compatibility())
        self.assertTrue(ParallelConfig('model',world_size=4,decode_fastpath=True,elastic_kv=True).compatibility()['elastic_kv'])
        with self.assertRaises(ValueError):ParallelConfig('model',elastic_kv=True)

    def test_accounting_separates_reserved_addresses_from_backing(self):
        import torch
        from ember.resources.execution_resources import ExecutionResources
        from tests.test_resource_schema import scope
        storage=torch.empty(1024,dtype=torch.uint8)
        resources=ExecutionResources(scope())
        resources.tensor('kv:key',storage[:512],owner='kv-cache')
        resources.tensor('kv:value',storage[512:],owner='kv-cache')
        committed=[256]
        resources.residency(storage,lambda:{'resident_bytes':committed[0]})
        resources.seal()
        self.assertEqual(resources.memory_report()['virtual_bytes'],1024)
        self.assertEqual(resources.memory_report()['storage_bytes'],256)
        committed[0]=512
        self.assertEqual(resources.memory_report()['storage_bytes'],512)
        resources.close()


if __name__=='__main__':unittest.main()
