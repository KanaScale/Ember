"""CPU controls for the TP memory attribution experiment."""
from dataclasses import replace
import unittest

from ember.cache.capacity_plan import physical_kv_budget
from ember.cache.kv_residency import KVResidencyTracker
from ember.distributed.config import ParallelConfig
from ember.resources.blas_workspace import compute_workspace_plan
from ember.resources.resource_plan import compile_plan
from ember.resources.workspace_plan import attention_workspace_plan


class MemoryAttribution(unittest.TestCase):
    def test_layout_controls_preserve_compute_bindings(self):
        attention = attention_workspace_plan((1,2,4,8,16,32,64),prefill=True,strategy='all-shared')
        private = compile_plan(attention.resources,attention.operations)
        for control, base, mib in [('',attention,128),('attention',private,1024),('blas',attention,160)]:
            plan = compute_workspace_plan(base,isolation=control)
            self.assertEqual(plan.storage_bytes, mib*2**20)
            slots = {name:slot for name,slot,_ in plan.bindings}
            self.assertEqual(slots['blas.float']==slots['decode.1.float'], control!='blas')
            self.assertEqual(len({slots[x.id] for x in attention.resources}),8 if control=='attention' else 1)

    def test_load_controls_do_not_change_graph_identity(self):
        cfg = ParallelConfig('model',world_size=4,mode='load',archive='archive',decode_fastpath=True,
                             elastic_kv=True,device_memory_budget_mib=24576,
                             operator_resources=True,shared_blas_workspace=True)
        for layout in ('attention','blas','activations','graphs'):
            self.assertNotEqual(cfg.compatibility(),replace(cfg,memory_isolation=layout).compatibility())
        for layout in ('','kv'):
            fixed = replace(cfg,memory_isolation=layout,load_kv_groups=165)
            self.assertEqual(cfg.compatibility(),fixed.compatibility())
        with self.assertRaises(ValueError):
            replace(cfg,memory_isolation='kv')

    def test_precommitted_groups_stay_mapped_when_idle(self):
        tracker = KVResidencyTracker(32,pinned=3)
        tracker.retain(63)
        tracker.reserve([2])
        self.assertIsNone(tracker.take())
        tracker.drop(63)
        tracker.reserve([])
        self.assertIsNone(tracker.take())
        self.assertEqual(tracker.mapped,{0,1,2})

    def test_fixed_groups_are_checked_against_tightest_rank(self):
        plans = [dict(group_bytes=32,virtual_bytes=512)]*2
        states = [dict(total_bytes=1024,device_used_bytes=n,kv_resident_bytes=32) for n in (96,128)]
        self.assertEqual(physical_kv_budget(plans,states,192)['kv_group_limit'],3)
        self.assertEqual(physical_kv_budget(plans,states,192,fixed_groups=2)['kv_budget_bytes'],64)
        with self.assertRaises(ValueError):
            physical_kv_budget(plans,states,192,fixed_groups=4)
