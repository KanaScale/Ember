"""Preparation-time sizing and persistence contract, without CUDA."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import torch

from ember.workspace_plan import (QWEN_SIGNATURE, QWEN_LONG_SIGNATURE, QUALIFIED_SIGNATURE,
    compact_decode_int_qualified, bind_decode_int_workspace)
from ember.execution_resources import ExecutionResources
from tests.test_resource_schema import scope


class CompactWorkspaceTests(unittest.TestCase):
    def test_qualification_requires_shape_and_actual_backend(self):
        buckets = (1, 2, 4, 8, 16, 32, 64)
        with patch('ember.workspace_plan.qualified_backend_files', return_value=True):
            self.assertTrue(compact_decode_int_qualified(buckets, QWEN_SIGNATURE))
            self.assertTrue(compact_decode_int_qualified(buckets, QWEN_LONG_SIGNATURE))
            self.assertFalse(compact_decode_int_qualified(buckets[:-1], QWEN_SIGNATURE))
            self.assertFalse(compact_decode_int_qualified(buckets, QUALIFIED_SIGNATURE))
        with patch('ember.workspace_plan.qualified_backend_files', return_value=False):
            self.assertFalse(compact_decode_int_qualified(buckets, QWEN_SIGNATURE))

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
