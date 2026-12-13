"""Packet semantics, DMA ownership and cumulative model execution on CPU."""
from contextlib import nullcontext
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ember.resources.step_resources import StepResources
from ember.execution.execution_plan import DecodeExecutionPlan, PrefillExecutionPlan
from ember.resources.execution_resources import ExecutionResources
from ember.scheduling.scheduler import StepPlan, TokenTask, ChunkPlan
from ember.resources.activation_arena import ActivationArena
from ember.resources.workspace_plan import attention_workspace_plan
from tests.test_activation_arena import model_for, cache_for
from tests.test_resource_schema import scope


def make():
    return StepResources(4,8,12,4,scope(),device='cpu')


class StepResourceTests(unittest.TestCase):
    def test_paged_decode_preserves_unused_tail_and_dense_decode_refills_it(self):
        resources=make();head=4*resources.max_batch
        resources.host_packets['decode'].fill_(111)
        resources.device_packets['decode'].fill_(222)
        plan=StepPlan((TokenTask('r',7,1,5,(4,5),2,True),))
        resources.prepare_decode(4,plan,dense_context=False)
        self.assertTrue((resources.host_packets['decode'][head:]==111).all())
        self.assertTrue((resources.device_packets['decode']==222).all())
        resources.fill_decode(4,plan,dense_context=False,prepared=True)
        self.assertEqual(resources.decode_views(4)['token_ids'].tolist(),[7,0,0,0])
        self.assertEqual(resources.decode_views(4)['context_lengths'].tolist(),[2,1,1,1])
        self.assertTrue((resources.device_packets['decode'][head:]==222).all())
        resources.fill_decode(4,plan,dense_context=True)
        self.assertEqual(resources.decode_views(4)['context_slots'][0,:3].tolist(),[4,5,0])
        self.assertEqual(resources.decode_views(4)['context_slots'][1:].count_nonzero().item(),0)
        resources.close()

    def test_buckets_share_fields_and_padding_is_reset(self):
        resources = make()
        one,four = resources.decode_views(1),resources.decode_views(4)
        for name in one:
            self.assertEqual(one[name].data_ptr(),four[name].data_ptr())
        full = StepPlan(tuple(TokenTask(str(i),i+10,2,i+4,(i+4,i+8,i+12),3,True) for i in range(4)))
        resources.fill_decode(4,full,dense_context=True)
        self.assertEqual(four['token_ids'].tolist(),[10,11,12,13])
        resources.fill_decode(4,StepPlan((full.tasks[0],)),dense_context=True)
        self.assertEqual(four['context_lengths'].tolist(),[3,1,1,1])
        self.assertEqual(four['positions'].tolist(),[2,0,0,0])
        self.assertEqual(four['context_slots'][1:].count_nonzero().item(),0)
        resources.close()

    def test_prefill_and_decode_reuse_packet_storage_without_stale_contents(self):
        resources = make()
        self.assertEqual(resources.device_packets['decode'].data_ptr(),resources.device_packets['prefill'].data_ptr())
        chunks = (ChunkPlan('a',2,(7,8,9),(6,7,8),(4,5),True),ChunkPlan('b',0,(11,13),(16,17),(),False))
        with patch('torch.tensor',side_effect=AssertionError('temporary input tensor')):
            tensors = resources.prefill_inputs(chunks,sample=True)
        self.assertEqual([t.tolist() for t in tensors],[[7,8,9,11,13],[2,3,4,0,1],[6,7,8,16,17],[2],[]])
        tensors = resources.prefill_inputs(chunks[:1],sample=False,single=True)
        self.assertEqual(tensors[-1].tolist(),[4,5])
        self.assertEqual(tensors[-2].numel(),0)
        resources.fill_decode(1,StepPlan((TokenTask('r',3,0,4,(4,),1,True),)),dense_context=True)
        self.assertEqual(resources.decode_views(4)['context_lengths'].tolist(),[1,1,1,1])
        resources.close()

    def test_global_dma_event_precedes_cross_phase_host_mutation(self):
        resources = make()
        resources.host_packets['decode'].fill_(777)
        resources.event = Mock()
        resources.in_flight = True
        resources.event.synchronize.side_effect = lambda: self.assertEqual(resources.host_packets['decode'][0].item(),777)
        resources.prefill_inputs((ChunkPlan('r',0,(2,),(4,),(),True),),sample=True)
        resources.event.synchronize.assert_called_once()
        self.assertFalse(resources.in_flight)
        resources.close()

    def test_metadata_uses_fixed_views_and_no_tensor_construction(self):
        resources = make()
        with patch('torch.tensor',side_effect=AssertionError('temporary tensor')):
            first = resources.attention_metadata(kv=(0,2),indices=(1,2),last=(3,))
            addresses = [t.data_ptr() for t in first]
            second = resources.attention_metadata(kv=(0,1),indices=(7,),last=(1,))
            self.assertEqual([t.data_ptr() for t in second],addresses)
            self.assertEqual([t.tolist() for t in second],[[0,1],[7],[1]])
            self.assertTrue((resources.metadata_views['indices'][1:] == 0).all())
        resources.close()

    def test_packet_capacity_never_resizes_backing(self):
        resources = make()
        before = resources.device.addresses()
        with self.assertRaises((ValueError,RuntimeError)):
            resources.prefill_inputs((ChunkPlan('r',0,tuple(range(9)),tuple(range(9)),(),True),),sample=True)
        self.assertEqual(before,resources.device.addresses())
        resources.close()

    def test_contract_accounting_and_graph_lease(self):
        resources = make()
        contract = ExecutionResources(scope())
        resources.register_resources(contract)
        contract.seal()
        expected = sum(b.plan.storage_bytes for b in (resources.host,resources.device,resources.metadata))
        self.assertEqual(contract.memory_report()['storage_bytes'],expected)
        self.assertEqual(resources.description(),json.loads(json.dumps(resources.description())))
        self.assertEqual(len(resources.host.plan.slots),1)
        resources.pin_graph(1)
        resources.pin_graph(4)
        with self.assertRaisesRegex(RuntimeError,'graphs still'):
            resources.close()
        resources.unpin_graph(1)
        resources.unpin_graph(4)
        contract.close()
        resources.close()

    @torch.inference_mode()
    def test_cumulative_arena_and_step_inputs_match_model_and_kv(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)
        baseline = model_for()
        model = copy.deepcopy(baseline)
        arena = ActivationArena(model,8,scope())
        step = make()
        cache,reference = cache_for(model),cache_for(baseline)
        decode = DecodeExecutionPlan(model,cache,max_context=12,activation_arena=arena,step_resources=step,
            workspace_plan=attention_workspace_plan(()))
        entries = {n:decode._allocate(n) for n in (1,2,4)}
        # Shared fixed fields are valid for all bucket warmups before the first fill.
        for entry in entries.values():
            self.assertTrue((entry.context_lengths == 1).all())
        with patch('ember.resources.resource_runtime.workspace_scope',return_value=scope()):
            decode.bind_execution_resources(entries)
        for n in (4,1,2):
            cache.key.zero_(); cache.value.zero_(); reference.key.zero_(); reference.value.zero_()
            for bound in (step.host,step.device,step.metadata):
                for tensor in bound.provider.tensors.values():
                    tensor.fill_(1000000)
            plan = StepPlan(tuple(TokenTask(str(i),i+1,0,i+4,(i+4,),1,True) for i in range(n)))
            decode._fill(entries[n],plan)
            actual = decode._forward(entries[n]).clone()
            entry = entries[n]
            expected = baseline(entry.token_ids,entry.positions,entry.write_slots,entry.context_slots,entry.context_lengths,reference)
            torch.testing.assert_close(actual,expected.argmax(-1),rtol=0,atol=0)
            torch.testing.assert_close(decode._forward(entries[n], logits_required=True),expected,rtol=0,atol=0)
            torch.testing.assert_close(cache.key,reference.key,rtol=0,atol=0)
            torch.testing.assert_close(cache.value,reference.value,rtol=0,atol=0)
        config = SimpleNamespace(prefill_chunk_size=8,attention='torch',decode_fastpath=True)
        prefill = PrefillExecutionPlan(model,cache,None,config,0,step_resources=step)
        with patch('torch.cuda.stream',return_value=nullcontext()):
            for start,end in ((0,3),(3,7)):
                tokens,slots = tuple(range(start+1,end+1)),tuple(range(start+4,end+4))
                chunk = ChunkPlan('r',start,tokens,slots,tuple(range(4,start+4)),True)
                actual = prefill(chunk,()).clone()
                expected = baseline.prefill_chunk(torch.tensor(tokens),torch.tensor(slots),
                    torch.tensor(chunk.past_slots,dtype=torch.long),reference,sample=True)
                torch.testing.assert_close(actual,expected.argmax(-1),rtol=0,atol=0)
            chunks = (ChunkPlan('a',0,(3,7),(16,17),(),True),ChunkPlan('b',0,(11,13,17),(20,21,22),(),True))
            original = PrefillExecutionPlan(baseline,reference,None,config,0)
            actual = prefill.batch(chunks,()).clone()
            expected = original.batch(chunks,())
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(cache.key,reference.key,rtol=0,atol=0)
        torch.testing.assert_close(cache.value,reference.value,rtol=0,atol=0)
        decode.pin_graph_resources(4)
        self.assertTrue(step.device.graph_is_pinned('4'))
        decode.unpin_graph_resources(4)
        decode.close_resources()

    def test_attention_plans_consume_staged_metadata_synchronously(self):
        from ember.execution.prefill_attention import PagedChunkAttention
        step = make()
        model,cache = model_for(),cache_for(model_for())
        decode = DecodeExecutionPlan(model,cache,max_context=12,step_resources=step)
        seen = []
        def plan(*args,**kwargs):
            self.assertFalse(kwargs['non_blocking'])
            seen.append([t.clone().tolist() for t in args])
        entry = SimpleNamespace(decode_attention=SimpleNamespace(plan=plan),last_page_host=None)
        prefill = object.__new__(PagedChunkAttention)
        prefill.turnover = False
        prefill.torch,prefill.step_resources,prefill.wrapper = torch,step,SimpleNamespace(plan=plan)
        prefill.plan_calls = 0
        prefill.plan_seconds = prefill.metadata_seconds = prefill.tensor_seconds = prefill.wrapper_plan_seconds = 0
        with patch('torch.tensor',side_effect=AssertionError('temporary metadata')):
            decode._plan_attention(entry,[0,1],[2],[3])
            prefill.plan_batch((ChunkPlan('r',0,(1,2),(4,5),(),True),),((1,),),
                page_size=4,num_qo_heads=4,num_kv_heads=2,head_dim=8,dtype=torch.float32)
        self.assertEqual(seen,[[[0,1],[2],[3]],[[0,2],[0,1],[1],[2]]])
        step.close()


if __name__ == '__main__':
    unittest.main()
