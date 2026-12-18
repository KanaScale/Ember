import dataclasses
import unittest

from ember.cache.capacity_plan import physical_kv_budget
from ember.cache.kv_residency import KVResidencyTracker
from ember.scheduling.scheduler import Scheduler, Request
from ember.distributed.config import ParallelConfig


class LoadMemoryBudgetTests(unittest.TestCase):
    def config(self, **kwargs):
        return ParallelConfig('model', mode='load', archive='archive', elastic_kv=True,
                        decode_fastpath=True, device_memory_budget_mib=24576, **kwargs)

    def test_override_preserves_old_archive_identity(self):
        base = self.config()
        for limit in (20480, 32768):
            candidate = dataclasses.replace(base, load_device_memory_budget_mib=limit)
            self.assertEqual(candidate.compatibility(), base.compatibility())
            self.assertNotIn('load_device_memory_budget_mib', candidate.compatibility())

    def test_physical_cap_is_runtime_only(self):
        from ember.cache.capacity_plan import capped_kv_budget
        cfg = self.config()
        self.assertEqual(self.config(kv_budget_mib=7800).compatibility(),cfg.compatibility())
        with self.assertRaises(ValueError):
            self.config(kv_budget_mib=7800,load_kv_groups=8)
        base = dict(kv_group_limit=28,kv_budget_bytes=28*310*1024**2)
        self.assertEqual(capped_kv_budget(base,7800)['kv_group_limit'],25)
        self.assertEqual(capped_kv_budget(base,9999),base)
        self.assertIs(capped_kv_budget(base,None),base)
        with self.assertRaises(ValueError):
            capped_kv_budget(base,309)

    def test_live_budget_resizes_admission_and_reservations(self):
        s = Scheduler(max_batch=2,max_context=64,block_size=4,num_blocks=15)
        tracker = KVResidencyTracker(4)
        s.configure_budget(tracker,4)
        s.submit(Request('a',tuple(range(20)),1))
        with self.assertRaises(RuntimeError):
            s.resize_kv(1)
        s._admit()
        chunk = s.plan_chunk('a',20)
        tracker.take()
        s.complete_chunk(chunk,1)
        s.resize_kv(1)
        self.assertEqual(tracker.take(),dict(commit=[],release=[1]))
        self.assertEqual(s.blocks.physical_capacity,3)
        with self.assertRaisesRegex(ValueError,'physical KV'):
            s.submit(Request('b',tuple(range(20)),1))
        s.resize_kv(4)
        self.assertEqual(s.blocks.physical_capacity,14)
        self.assertEqual(tracker.group_limit,4)
        s.submit(Request('c',tuple(range(20)),1))
        s._admit()
        self.assertTrue(s.is_active('c'))

    def test_override_requires_saved_budget_geometry(self):
        for changes in ({'mode': 'save'}, {'device_memory_budget_mib': 0},
                        {'load_device_memory_budget_mib': -1}):
            kwargs = dataclasses.asdict(self.config(load_device_memory_budget_mib=32768))
            kwargs.update(changes)
            with self.assertRaises(ValueError):
                ParallelConfig(**kwargs)

    def test_budget_is_bounded_by_saved_virtual_capacity_and_device(self):
        plans = [{'group_bytes': 32, 'virtual_bytes': 320}] * 2
        snapshots = [{'total_bytes': 1200, 'device_used_bytes': 1032, 'kv_resident_bytes': 32}] * 2
        self.assertEqual(physical_kv_budget(plans, snapshots, 2000)['kv_group_limit'], 6)
        snapshots[0]['total_bytes'] = snapshots[1]['total_bytes'] = 4000
        self.assertEqual(physical_kv_budget(plans, snapshots, 2000)['kv_group_limit'], 10)

    def test_same_virtual_layout_admits_more_with_larger_physical_budget(self):
        # Qwen3-32B TP4: 1 MiB/page; 32 pages/slab, max context 4096.
        admitted = []
        for groups in (217, 473):
            scheduler = Scheduler(max_batch=64, max_context=4096, block_size=16, num_blocks=16385)
            scheduler.configure_budget(KVResidencyTracker(32), groups)
            for i in range(64):
                scheduler.submit(Request(str(i), (i + 1,) * 2048, 1024))
            scheduler._admit()
            admitted.append(len(scheduler._active))
            self.assertEqual(scheduler.preemptions, 0)
            self.assertEqual(len(scheduler.blocks.references), 16385)
        self.assertEqual(admitted, [36, 64])
