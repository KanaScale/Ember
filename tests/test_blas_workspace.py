import unittest
from dataclasses import replace
from ember.blas_workspace import BLAS_BYTES,compute_workspace_plan
from ember.workspace_plan import attention_workspace_plan
from ember.tp_contract import TPConfig


class BlasWorkspaceTests(unittest.TestCase):
    def test_equal_capacity_disjoint_operations_share_one_slot(self):
        base=attention_workspace_plan((1,2,4,8,16,32,64),prefill=True,strategy='all-shared')
        shared=compute_workspace_plan(base)
        self.assertEqual(shared.storage_bytes,base.storage_bytes)
        self.assertEqual(len(shared.slots),1)
        self.assertEqual(shared.slots[0].alignment,256)
        self.assertEqual({slot for _,slot,_ in shared.bindings},{base.slots[0].name})
        self.assertEqual(shared.resources[-1].storage.nbytes,BLAS_BYTES)
        self.assertTrue(all(o.serial_domain=='worker-compute' for o in shared.operations))
        self.assertTrue(all(len(o.uses)==1 and o.uses[0].access=='scratch' for o in shared.operations))
        self.assertNotEqual(base.digest,shared.digest)

    def test_unqualified_dedicated_layout_is_not_silently_shared(self):
        with self.assertRaisesRegex(ValueError,'qualified'):
            compute_workspace_plan(attention_workspace_plan((1,2),prefill=True))

    def test_disabled_compatibility_and_cumulative_configuration(self):
        base=TPConfig('model',world_size=4,decode_fastpath=True,operator_resources=True)
        self.assertNotIn('shared_blas_workspace',base.compatibility())
        enabled=replace(base,shared_blas_workspace=True)
        self.assertEqual({k:v for k,v in enabled.compatibility().items() if k!='shared_blas_workspace'},base.compatibility())
        for kwargs in ({'operator_resources':False},{'world_size':2}):
            with self.assertRaisesRegex(ValueError,'shared_blas_workspace'):replace(enabled,**kwargs)


if __name__=='__main__':unittest.main()
