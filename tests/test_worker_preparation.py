"""Early preparation must leave live device inputs and attention plans intact."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ember.execution.execution_plan import DecodeExecutionPlan
from ember.scheduling.scheduler import StepPlan, TokenTask, ChunkPlan
from ember.distributed.config import ParallelConfig
from ember.distributed.worker_preparation import WorkerPreparation
from tests.test_step_resources import make
from tests.test_activation_arena import model_for, cache_for


class WorkerPreparationTests(unittest.TestCase):
    def test_decode_preparation_preserves_device_and_defers_backend_plan(self):
        step = make()
        model = model_for()
        decode = DecodeExecutionPlan(model,cache_for(model),max_context=12,step_resources=step)
        wrapper = Mock()
        entry = SimpleNamespace(batch=4,decode_attention=wrapper,last_page_host=None)
        plan = StepPlan((TokenTask('a',7,1,5,(4,5),2,True),))
        step.device_packets['decode'].fill_(777)
        before = step.device_packets['decode'].clone()
        metadata = decode.prepare(entry,plan)
        torch.testing.assert_close(before,step.device_packets['decode'])
        wrapper.plan.assert_not_called()
        self.assertEqual([v.tolist() for v in metadata],[[0,1,2,3,4],[1,0,0,0],[2,1,1,1]])
        with patch.object(step,'fill_decode',wraps=step.fill_decode) as fill:
            decode._fill(entry,plan,track_copy=False,prepared=metadata)
        self.assertTrue(fill.call_args.kwargs['track_copy'])
        wrapper.plan.assert_called_once()
        self.assertEqual(step.decode_views(4)['token_ids'].tolist(),[7,0,0,0])
        step.close()

    def test_prefill_waits_only_for_host_dma_then_leaves_device_untouched(self):
        step = make()
        step.host_packets['prefill'].fill_(99)
        step.device_packets['prefill'].fill_(77)
        step.event = Mock()
        step.in_flight = True
        step.event.synchronize.side_effect = lambda: self.assertEqual(step.host_packets['prefill'][0].item(),99)
        chunks = (ChunkPlan('a',2,(7,8),(6,7),(4,5),True),)
        packet = step.prepare_prefill(chunks,sample=True,single=True)
        step.event.synchronize.assert_called_once()
        self.assertTrue((step.device_packets['prefill']==77).all())
        with patch.object(step,'prepare_prefill',side_effect=AssertionError('second preparation')):
            actual = step.prefill_inputs(chunks,sample=True,single=True,prepared=packet)
        self.assertEqual([v.tolist() for v in actual],[[7,8],[2,3],[6,7],[1],[4,5]])
        step.close()

    def test_joint_preparation_rotates_private_plans_without_draining(self):
        prep = object.__new__(WorkerPreparation)
        prep.stream,prep.ready = object(),Mock()
        prep.graphs = Mock()
        prep.attentions,prep.slot = [Mock(),Mock()],1
        prep.prefill = SimpleNamespace(graphs=None,step_resources=make(),config=SimpleNamespace(block_size=4),
            model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=4,num_key_value_heads=2,head_dim=8)),
            cache=SimpleNamespace(key=torch.empty(0)))
        prep.stats = dict(commands=0,pending_commands=0,decode_packets=0,prefill_plans=0,
                          prepare_seconds=0.,sampled_pending=0,sampled_gpu_busy=0)
        pipeline = SimpleNamespace(pending=True,event=Mock(),drain=Mock())
        pipeline.event.query.return_value = False
        command = dict(op='prefill_batch',chunks=(ChunkPlan('a',0,(7,),(4,),(),False),),
                       block_tables=((1,),),decode_plan=object())
        with patch('torch.cuda.stream',return_value=nullcontext()):
            _,first = prep.prepare(command,pipeline)
            self.assertIs(first[0],prep.attentions[1])
            prep.attentions[0].plan_batch.assert_not_called()
            _,second = prep.prepare(command,pipeline)
            self.assertIs(second[0],prep.attentions[0])
            self.assertEqual(prep.prepare({'op':'stats'},pipeline),(None,None))
        pipeline.drain.assert_not_called()
        self.assertEqual(prep.stats['sampled_gpu_busy'],2)
        self.assertEqual(prep.stats['prefill_plans'],2)
        prep.prefill.step_resources.close()

    def test_configuration_preserves_old_archive_when_disabled(self):
        args = dict(world_size=4,mode='load',archive='/archive',operator_resources=True,decode_fastpath=True)
        self.assertNotIn('worker_prepare_overlap',ParallelConfig('model',**args).compatibility())
        self.assertTrue(ParallelConfig('model',worker_prepare_overlap=True,**args).compatibility()['worker_prepare_overlap'])
        self.assertTrue(ParallelConfig('model',worker_prepare_overlap=True,**{**args,'world_size':2}).compatibility()['worker_prepare_overlap'])
        for override in ({'mode':'native'},{'prefill_chunk_size':0},{'operator_resources':False},{'world_size':3}):
            with self.subTest(override=override),self.assertRaises(ValueError):
                ParallelConfig('model',worker_prepare_overlap=True,**{**args,**override})


if __name__ == '__main__':
    unittest.main()
