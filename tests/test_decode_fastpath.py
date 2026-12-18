"""CPU checks of the fast path's data and resource ownership boundaries."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ember.execution.execution_plan import DecodeExecutionPlan, GraphEntry, pack_step_inputs
from ember.scheduling.scheduler import StepPlan, TokenTask
from ember.distributed.collective import Collective
from ember.distributed.config import ParallelConfig


class DecodeFastpathTests(unittest.TestCase):
    def test_packed_collective_uses_one_rendezvous_and_disjoint_aligned_views(self):
        from contextlib import ExitStack, nullcontext
        with ExitStack() as stack:
            def mock(name, **kwargs):
                return stack.enter_context(patch('ember.distributed.collective.' + name, **kwargs))
            mock('dist.get_rank', return_value=0)
            mock('dist.get_world_size', return_value=4)
            mock('dist.barrier')
            mock('torch.cuda.Stream')
            mock('torch.cuda.stream', return_value=nullcontext())
            mock('torch.cuda.synchronize')
            mock('symm.empty', side_effect=lambda n, dtype, device: torch.empty(n, dtype=dtype))
            rendezvous = mock('symm.rendezvous', return_value=SimpleNamespace(multicast_ptr=1))
            mock('torch.ops.symm_mem.one_shot_all_reduce')
            c = Collective(SimpleNamespace(group_name='test'), 33, fastpath=True,
                             gather_capacity=64, gather_dtype=torch.float32, pack_gather=True)
            with patch.object(c, '_reduce'), patch.object(c, 'all_gather'), \
                    patch('torch.zeros', return_value=None):
                c.prepare()
            rendezvous.assert_called_once()
            self.assertIs(c.handle, c.gather_handle)
            self.assertEqual(c.buffer.numel(), 33)
            self.assertEqual(c.gather_buffer.dtype, torch.float32)
            self.assertEqual(c.gather_buffer.numel(), 64)
            self.assertEqual(c.gather_buffer.data_ptr() - c.buffer.data_ptr(), 80)
            c.buffer.fill_(1)
            c.gather_buffer.fill_(2)
            self.assertTrue((c.buffer == 1).all())

    def test_packed_collective_changes_archive_identity(self):
        from dataclasses import replace
        base = ParallelConfig('model', world_size=4, decode_fastpath=True, mode='save', archive='/test')
        packed = replace(base, pack_tp_buffers=True)
        self.assertNotIn('pack_tp_buffers', base.compatibility())
        self.assertTrue(packed.compatibility()['pack_tp_buffers'])
        self.assertEqual(packed.compatibility(), replace(packed, mode='load').compatibility())
        for override in ({'world_size':2}, {'decode_fastpath':False}, {'decode_fusion':True}):
            with self.assertRaises(ValueError):
                replace(packed, **override)

    def test_packed_inputs_reset_padding_and_skip_dense_context(self):
        array = np.full(4 * (4 + 8), 777, dtype=np.int64)
        plan = StepPlan((TokenTask('r', 9, 2, 18, (16, 17, 18), 3, True),))
        self.assertEqual(pack_step_inputs(array, 4, 8, plan, dense_context=False), 16)
        np.testing.assert_array_equal(array[:16], [9,0,0,0, 2,0,0,0, 18,0,0,0, 3,1,1,1])
        self.assertTrue((array[16:] == 777).all())
        self.assertEqual(pack_step_inputs(array, 4, 8, plan, dense_context=True), len(array))
        np.testing.assert_array_equal(array[16:24], [16,17,18,0,0,0,0,0])
        self.assertTrue((array[24:] == 0).all())

    def test_pinned_source_reuse_waits_for_h2d_before_mutation(self):
        manager = object.__new__(DecodeExecutionPlan)
        manager.step_resources = None
        manager.max_context = 8
        manager.native_decode = False
        manager._fill_attention = Mock()
        host = torch.full((12,), 777, dtype=torch.long)
        device = torch.zeros_like(host)
        entry = GraphEntry(1, device[:1], device[1:2], device[2:3], device[4:].view(1, 8), device[3:4],
                           input_host=host, input_device=device, input_array=host.numpy(),
                           input_ready=Mock(), input_in_flight=True)
        entry.input_ready.synchronize.side_effect = lambda: self.assertEqual(host[0].item(), 777)
        manager._fill(entry, StepPlan((TokenTask('r', 9, 0, 1, (1,), 1, True),)))
        entry.input_ready.synchronize.assert_called_once()
        entry.input_ready.record.assert_called_once()
        self.assertEqual(device[0].item(), 9)

    def test_direct_row_projection_owns_independent_reduction_output(self):
        collective = Collective(None, 64, topology=(0, 4))
        collective.buffer = torch.zeros(64)
        collective._reduce = lambda value: value.mul_(4)
        x = torch.arange(12, dtype=torch.float32).reshape(3,4)
        weight = torch.arange(20, dtype=torch.float32).reshape(5,4)
        actual = collective.linear_reduce(x, weight)
        torch.testing.assert_close(actual, 4 * (x @ weight.t()))
        collective.buffer.zero_()
        self.assertGreater(actual.abs().sum().item(), 0)

    def test_completed_execution_needs_no_copy_event(self):
        manager = object.__new__(DecodeExecutionPlan)
        manager.step_resources = None
        manager.max_context = 8
        manager.native_decode = False
        manager._fill_attention = Mock()
        host = torch.zeros(12, dtype=torch.long)
        device = torch.zeros_like(host)
        entry = GraphEntry(1, device[:1], device[1:2], device[2:3], device[4:].view(1,8), device[3:4],
                           input_host=host, input_device=device, input_array=host.numpy(), input_ready=Mock())
        for token in (9, 10):
            plan = StepPlan((TokenTask('r', token, 0, 1, (1,), 1, True),))
            manager._fill(entry, plan, track_copy=False)
            self.assertEqual(device[0].item(), token)
        entry.input_ready.record.assert_not_called()
        entry.input_ready.synchronize.assert_not_called()
        self.assertFalse(entry.input_in_flight)

    def test_borrowed_rows_preserve_residual_across_buffer_reuse(self):
        def run(borrow):
            collective = Collective(None, 64, topology=(0, 4), borrow_reduce_output=borrow)
            collective.buffer = torch.zeros(64)
            collective._reduce = lambda value: value.mul_(4)
            residual = collective.all_reduce(torch.arange(15).float().view(3, 5) / 16)
            initial = residual.clone()
            value = residual / 8
            for _ in range(4):
                # Column projection consumes the previous row output first.
                column = value @ torch.arange(20).float().view(5, 4) / 32
                value = collective.linear_reduce(column, torch.arange(20).float().view(5, 4) / 64)
                self.assertEqual(value.data_ptr() == collective.buffer.data_ptr(), borrow)
                residual.add_(value)
                value.copy_(residual / 8)  # Model the fused add-norm's two outputs.
            result = value.clone()
            collective.buffer.fill_(999)
            self.assertFalse(torch.equal(residual, collective.buffer[:15].view(3,5)))
            return initial, residual, result
        for actual, expected in zip(run(True), run(False)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_borrowed_output_changes_archive_and_requires_tp4_fastpath(self):
        old = ParallelConfig('model', world_size=4, decode_fastpath=True).compatibility()
        new = ParallelConfig('model', world_size=4, decode_fastpath=True,
                       borrow_reduce_output=True).compatibility()
        self.assertNotIn('borrow_reduce_output', old)
        self.assertTrue(new['borrow_reduce_output'])
        for kwargs in ({'world_size': 4}, {'world_size': 2, 'decode_fastpath': True}):
            with self.assertRaises(ValueError):
                ParallelConfig('model', borrow_reduce_output=True, **kwargs)

    def test_multicast_gather_uses_same_dim_rank_major_output(self):
        collective = Collective(None, 64, topology=(0, 4), gather_capacity=64)
        collective.gather_buffer = torch.zeros(4 * 2 * 8)
        collective.multicast_gather = True
        collective.group = SimpleNamespace(group_name='test')
        value = torch.arange(16, dtype=torch.float32).view(2,8)
        def gather(local, group, out):
            self.assertEqual(out.shape, (8,8))
            for rank in range(4):
                out[rank*2:(rank+1)*2].copy_(local + rank)
        with patch.object(torch.ops.symm_mem, 'multimem_all_gather_out', side_effect=gather):
            result = collective.all_gather(value)
        self.assertEqual(result.shape, (4,2,8))
        torch.testing.assert_close(result[3], value + 3)
        collective.gather_buffer.zero_()
        torch.testing.assert_close(result[3], value + 3)

    def test_fastpath_changes_archive_execution_identity(self):
        old = ParallelConfig('model').compatibility()
        new = ParallelConfig('model', decode_fastpath=True).compatibility()
        self.assertNotIn('decode_fastpath', old)
        self.assertNotEqual(old, new)
        with self.assertRaises(ValueError):
            ParallelConfig('model', optimized=False, decode_fastpath=True)

    def test_attention_plan_reuses_only_identical_page_table(self):
        manager = object.__new__(DecodeExecutionPlan)
        manager.cache = SimpleNamespace(geometry=SimpleNamespace(kv_heads=4,head_dim=128,block_size=16),
                                        compute_dtype=torch.bfloat16,key=torch.empty(0,dtype=torch.bfloat16))
        manager.model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=32))
        manager.profile = manager.tensor_core_decode = False
        manager.step_resources = None
        manager.plan_reuses = 0
        host = torch.zeros(1,dtype=torch.int32)
        entry = GraphEntry(1,None,None,None,None,None,last_page_len=torch.zeros_like(host),
                           last_page_host=host,last_page_array=host.numpy(),decode_attention=Mock())
        manager._plan_attention(entry,[0,1],[7],[15])
        manager._plan_attention(entry,[0,1],[7],[16])
        self.assertEqual(entry.decode_attention.plan.call_count,1)
        self.assertEqual(entry.last_page_len.tolist(),[16])
        self.assertEqual(manager.plan_reuses,1)
        self.assertEqual(entry.decode_attention.plan.call_args.kwargs['q_data_type'],torch.bfloat16)
        # A page boundary or a different physical allocation must refresh all metadata.
        manager._plan_attention(entry,[0,2],[7,9],[1])
        manager._plan_attention(entry,[0,2],[12,13],[1])
        self.assertEqual(entry.decode_attention.plan.call_count,3)
        # Restore invalidation forces an initial refresh even for the same page table.
        entry.attention_metadata_key = None
        manager._plan_attention(entry,[0,2],[12,13],[1])
        self.assertEqual(entry.decode_attention.plan.call_count,4)

    def test_input_fence_covers_last_page_upload(self):
        manager = object.__new__(DecodeExecutionPlan)
        manager.step_resources = None
        manager.max_context = 8
        host = torch.zeros(12,dtype=torch.long)
        device = torch.zeros_like(host)
        order = []
        manager._fill_attention = lambda *args: order.append('metadata')
        event = Mock()
        event.record.side_effect = lambda: order.append('fence')
        entry = GraphEntry(1,device[:1],device[1:2],device[2:3],device[4:].view(1,8),device[3:4],
                           input_host=host,input_device=device,input_array=host.numpy(),input_ready=event)
        manager._fill(entry,StepPlan((TokenTask('r',9,0,1,(1,),1,True),)))
        self.assertEqual(order,['metadata','fence'])


if __name__ == '__main__':
    unittest.main()
