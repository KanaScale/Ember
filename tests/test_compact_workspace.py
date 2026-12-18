"""Preparation-time sizing and persistence contract, without CUDA."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import torch

from ember.resources.workspace_plan import (QWEN_TP2_SIGNATURE, attention_policy, QWEN_REPLICA_SIGNATURE, QWEN_SIGNATURE, QWEN_LONG_SIGNATURE, QUALIFIED_SIGNATURE,
    compact_decode_int_qualified, bind_decode_int_workspace, tensor_core_decode_qualified)
from ember.resources.execution_resources import ExecutionResources
from ember.execution.execution_plan import DecodeExecutionPlan, GraphEntry
from tests.test_resource_schema import scope


class CompactWorkspaceTests(unittest.TestCase):
    def test_tensor_core_metadata_and_backend_change_the_archive_identity(self):
        model = SimpleNamespace(named_parameters=lambda **kw: (), named_buffers=lambda **kw: (),
                                named_modules=lambda: (), modules=lambda: ())
        cache = SimpleNamespace(key=torch.zeros(1), value=torch.zeros(1), virtual=None, groups=(),
                                register_resources=lambda resources: None)
        entry = GraphEntry(1, *(torch.zeros(1,dtype=torch.int64) for _ in range(5)))
        entry.decode_attention = SimpleNamespace(_int_workspace_buffer=torch.empty(128,dtype=torch.uint8))
        legacy = DecodeExecutionPlan(model,cache,max_context=4096)
        candidate = DecodeExecutionPlan(model,cache,max_context=4096)
        with patch('ember.resources.resource_runtime.workspace_scope',return_value=scope()):
            legacy.bind_execution_resources({1:entry})
            candidate.tensor_core_decode = True
            entry.qo_indptr = torch.arange(2,dtype=torch.int32)
            candidate.bind_execution_resources({1:entry})
        self.assertNotEqual(legacy.resources.digest,candidate.resources.digest)
        self.assertEqual(candidate.resources.views['decode.1.qo_indptr']['shape'],[2])
        self.assertEqual(entry.pointers()['qo_indptr'],entry.qo_indptr.data_ptr())
        self.assertFalse(candidate.resources.contracts['decode_attention']['disable_split_kv'])
        self.assertNotIn('decode_attention',legacy.resources.contracts)

    def test_tensor_core_policy_keeps_unqualified_backends_and_shapes_unchanged(self):
        buckets = (1, 2, 4, 8, 16, 32, 64)
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
            self.assertTrue(tensor_core_decode_qualified(buckets, QWEN_LONG_SIGNATURE))
            self.assertFalse(tensor_core_decode_qualified(buckets, QWEN_SIGNATURE))
            self.assertFalse(tensor_core_decode_qualified(buckets[:-1], QWEN_LONG_SIGNATURE))
            self.assertFalse(tensor_core_decode_qualified(buckets, QUALIFIED_SIGNATURE))
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
            self.assertFalse(tensor_core_decode_qualified(buckets, QWEN_LONG_SIGNATURE))

    def test_tp2_tc_preserves_saved_simt_and_requires_exact_backend(self):
        shape = QWEN_TP2_SIGNATURE
        buckets = (1, 2, 4, 8, 16, 32, 64)
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
            self.assertTrue(tensor_core_decode_qualified(buckets, shape))
            self.assertFalse(attention_policy(buckets, shape, 'dedicated').tensor_core)
            self.assertFalse(tensor_core_decode_qualified(buckets, (*shape[:6], 2, *shape[7:])))
            self.assertFalse(tensor_core_decode_qualified(buckets[:-1], shape))
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
            self.assertFalse(tensor_core_decode_qualified(buckets, shape))
            with self.assertRaises(ValueError):
                attention_policy(buckets, shape, 'dedicated-tc')

    def test_replica_tc_decode_keeps_legacy_archive_and_workspace_policy(self):
        shape = QWEN_REPLICA_SIGNATURE
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
            self.assertTrue(tensor_core_decode_qualified((1, 2, 4), shape))
            self.assertFalse(tensor_core_decode_qualified((1, 2, 4), (*shape[:4], 128, *shape[5:])))
            self.assertFalse(tensor_core_decode_qualified((1, 2), shape))
            self.assertFalse(compact_decode_int_qualified((1, 2, 4), shape))
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
            self.assertFalse(tensor_core_decode_qualified((1, 2, 4), shape))

    def test_qualification_requires_shape_and_actual_backend(self):
        buckets = (1, 2, 4, 8, 16, 32, 64)
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
            self.assertTrue(compact_decode_int_qualified(buckets, QWEN_SIGNATURE))
            self.assertTrue(compact_decode_int_qualified(buckets, QWEN_LONG_SIGNATURE))
            self.assertFalse(compact_decode_int_qualified(buckets[:-1], QWEN_SIGNATURE))
            self.assertFalse(compact_decode_int_qualified(buckets, QUALIFIED_SIGNATURE))
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
            self.assertFalse(compact_decode_int_qualified(buckets, QWEN_SIGNATURE))

    def test_separate_query_storage_and_window_sizing(self):
        wrapper = SimpleNamespace(device='cpu', _float_workspace_buffer=torch.empty(1024,dtype=torch.uint8),
            workspace_size=Mock(return_value=(512,1016)), reset_workspace_buffer=Mock())
        bind_decode_int_workspace(wrapper,batch=1,max_context=1024,num_qo_heads=16,num_kv_heads=2,
            head_dim=128,page_size=16,dtype=torch.bfloat16,kv_dtype=torch.float8_e4m3fn,window_left=511)
        meta = wrapper.workspace_size.call_args.kwargs
        self.assertEqual((meta['q_data_type'],meta['kv_data_type'],meta['window_left']),
                         (torch.bfloat16,torch.float8_e4m3fn,511))

    def test_size_at_context_bound_preserves_float_and_independent_storage(self):
        outputs = []
        scratch = torch.empty(1024, dtype=torch.uint8)
        for batch in (1, 4):
            wrapper = SimpleNamespace(device='cpu', _float_workspace_buffer=scratch,
                workspace_size=Mock(return_value=(512, 1016)), reset_workspace_buffer=Mock())
            bind_decode_int_workspace(wrapper, batch=batch, max_context=63,
                num_qo_heads=16, num_kv_heads=2, head_dim=128, page_size=16, dtype=torch.bfloat16)
            args, kwargs = wrapper.workspace_size.call_args
            self.assertEqual(args[0].tolist(), [4*i for i in range(batch+1)])
            self.assertEqual(args[1].numel(), 4*batch)
            self.assertEqual(args[2].tolist(), [15]*batch)
            self.assertTrue(kwargs['disable_split_kv'])
            original, compact = wrapper.reset_workspace_buffer.call_args.args
            self.assertIs(original, scratch)
            self.assertEqual(compact.numel(), 1016)
            outputs.append(compact)
        self.assertNotEqual(outputs[0].data_ptr(), outputs[1].data_ptr())
        # Actual storage size participates in the existing archive contract.
        digests = []
        for size in (8*1024*1024, 1016):
            resources = ExecutionResources(scope())
            resources.tensor('decode.1.int_workspace', torch.empty(size, dtype=torch.uint8),
                             owner='attention', bucket=1)
            resources.seal()
            digests.append(resources.digest)
        self.assertNotEqual(*digests)


if __name__ == '__main__':
    unittest.main()
