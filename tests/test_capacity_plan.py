import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ember.cache.capacity_plan import agreed_kv_capacity, plan_kv_capacity
from ember.cache.kv_cache import CacheGeometry, kv_resource_specs
from ember.distributed.config import ParallelConfig
from ember.resources.workspace_plan import attention_workspace_plan, tp_workspace_plan


class CapacityPlanTests(unittest.TestCase):
    def plan(self, *, strategy='all-shared', blocks=40, automatic=True, context=64):
        workspace = attention_workspace_plan((1, 2, 4, 8, 16, 32, 64), prefill=True, strategy=strategy)
        kv = kv_resource_specs(CacheGeometry(64, blocks, 16, 2, 128), 'bfloat16')
        return plan_kv_capacity(workspace, kv, base_blocks=blocks, max_batch=64,
            max_context=context, block_size=16, automatic=automatic)

    def test_qwen_budget_becomes_capacity_and_stays_within_original_budget(self):
        plan = self.plan()
        self.assertEqual(plan.bytes_per_block, 1024**2)
        self.assertEqual(plan.reclaimed_bytes, 896 * 1024**2)
        self.assertEqual(plan.blocks, 257)
        self.assertEqual(plan.invested_bytes, 217 * 1024**2)
        self.assertLessEqual(plan.invested_bytes, plan.reclaimed_bytes)
        self.assertEqual(plan.description(), json.loads(json.dumps(plan.description())))

    def test_no_savings_and_opt_out_keep_capacity(self):
        self.assertEqual(self.plan(strategy='dedicated').blocks, 40)
        self.assertEqual(self.plan(automatic=False).blocks, 40)
        self.assertEqual(self.plan(blocks=1024).blocks, 1024)

    def test_budget_not_demand_limits_long_context_growth(self):
        plan = self.plan(context=4096)
        self.assertEqual(plan.blocks, 936)
        self.assertEqual(plan.invested_bytes, plan.reclaimed_bytes)

    def test_partial_final_page_is_counted(self):
        self.assertEqual(self.plan(context=65).demand_blocks, 321)

    def test_virtual_capacity_uses_demand_without_spending_extra_physical_credit(self):
        workspace=attention_workspace_plan((1,2,4,8,16,32,64),prefill=True,strategy='all-shared')
        kv=kv_resource_specs(CacheGeometry(64,4097,16,2,128),'bfloat16')
        plan=plan_kv_capacity(workspace,kv,base_blocks=4097,max_batch=64,max_context=4096,
                              block_size=16,automatic=True,virtual_capacity=True)
        self.assertEqual(plan.blocks,16385)
        self.assertEqual(plan.invested_bytes,896*1024**2)
        self.assertTrue(plan.description()['virtual_capacity'])

    def test_fused_decode_has_no_workspace_credit(self):
        workspace = attention_workspace_plan((), prefill=True)
        kv = kv_resource_specs(CacheGeometry(64, 40, 16, 2, 128), 'bfloat16')
        plan = plan_kv_capacity(workspace, kv, base_blocks=40, max_batch=64,
            max_context=64, block_size=16, automatic=True)
        self.assertEqual((plan.blocks, plan.reclaimed_bytes), (40, 0))

    def test_workers_must_agree_before_scheduler_publication(self):
        record = self.plan().description()
        ranks = [{'kv_capacity': record}, {'kv_capacity': dict(record)}]
        self.assertEqual(agreed_kv_capacity(ranks), 257)
        ranks[1]['kv_capacity']['blocks'] = 40
        with self.assertRaisesRegex(ValueError, 'plans differ'):
            agreed_kv_capacity(ranks)

    def test_qwen_preallocation_plan_is_backend_qualified(self):
        config = ParallelConfig('model', world_size=4, max_batch=64, max_context=64, decode_fastpath=True)
        model = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=128)
        for qualified, slots in ((True, 1), (False, 11)):
            with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=qualified):
                plan = tp_workspace_plan(config, model, capability=(9, 0), torch_version='2.14.1+cu130')
                self.assertEqual(len(plan.slots), slots)

    def test_auto_policy_is_persistent_identity(self):
        fixed = ParallelConfig('model').compatibility()
        auto = ParallelConfig('model', auto_kv_capacity=True).compatibility()
        self.assertNotIn('auto_kv_capacity', fixed)
        self.assertTrue(auto['auto_kv_capacity'])


if __name__ == '__main__':
    unittest.main()
