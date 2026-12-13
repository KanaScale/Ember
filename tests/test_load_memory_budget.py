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
