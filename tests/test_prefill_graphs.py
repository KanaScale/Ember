from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import sys
import time
import unittest
from unittest.mock import Mock, patch

import torch

from ember.execution.execution_plan import PrefillExecutionPlan
from ember.graphs.graph_manager import GraphManager
from ember.graphs.prefill_graphs import PrefillGraphs, graph_key, graph_shapes
from ember.execution.prefill_attention import batch_page_metadata
from ember.scheduling.scheduler import ChunkPlan
from ember.distributed.config import ParallelConfig
from tests.test_step_resources import make


def chunk(count, sample=False):
    return ChunkPlan('a',0,(7,)*count,tuple(range(count)),(),sample)


class PrefillGraphTests(unittest.TestCase):
    def test_exact_shape_only_and_sampling_keeps_existing_execution(self):
        shapes=graph_shapes(SimpleNamespace(prefill_chunk_size=128,max_batch=64,prefill_tail_graphs=False,coalesce_prefill=False))
        self.assertEqual(shapes,((128,1),(192,2)))
        for chunks,key in [((chunk(128),),(128,1)),((chunk(64),chunk(128)),(192,2)),
                           ((chunk(64),chunk(64)),None),((chunk(127),),None),
                           ((chunk(128,True),chunk(64)),None),((chunk(64),)*3,None)]:
            self.assertEqual(graph_key(chunks,shapes),key)

    def test_inactive_plans_alternate_independently_per_shape(self):
        owner=object.__new__(PrefillGraphs)
        pair=[SimpleNamespace(attention=object()),SimpleNamespace(attention=object())]
        owner.by_shape={(128,1):pair};owner.next_slot={(128,1):0}
        self.assertIs(owner.select((chunk(128),)),pair[0].attention)
        self.assertIsNone(owner.select((chunk(128,True),)))
        self.assertIs(owner.select((chunk(128),)),pair[1].attention)
        self.assertIs(owner.select((chunk(128),)),pair[0].attention)

    def test_seed_plans_cover_short_and_maximum_context_without_padding(self):
        owner=object.__new__(PrefillGraphs)
        owner.prefill=SimpleNamespace(config=SimpleNamespace(prefill_chunk_size=128,block_size=16,max_context=4096))
        for rows,batch in ((128,1),(128,2),(192,2),(16,1),(32,2),(64,4),(80,5)):
            for long in (False,True):
                chunks,tables=owner.seed(rows,batch,long_context=long)
                qo,kv,indices,last=batch_page_metadata(chunks,tables,16)
                self.assertEqual(qo[-1],rows)
                self.assertEqual(len(qo),batch+1)
                self.assertEqual(kv[-1],len(indices))
                for c,blocks in zip(chunks,tables):
                    self.assertEqual(c.start+len(c.token_ids),4096 if long else len(c.token_ids))
                    self.assertEqual(c.write_slots[0],blocks[0]*16+c.start)
                    self.assertFalse(c.sample)

    def test_replay_uploads_new_packet_and_waits_plan_without_model_submission(self):
        step=make()
        p=object.__new__(PrefillExecutionPlan)
        p.stream=Mock();p.output_scope=nullcontext;p.step_resources=step
        p.model=Mock();p.config=SimpleNamespace(decode_fastpath=True);p.rank=0
        p.graphs=Mock();p.greedy_output=True;p.distributed_output=False
        attention=SimpleNamespace(graph_entry=object())
        chunks=(chunk(3),);packet=step.prepare_prefill(chunks,sample=True)
        ready=object()
        with patch('torch.cuda.stream',return_value=nullcontext()):
            self.assertIsNone(p.batch(chunks,(),prepared=(attention,packet,ready)))
        p.stream.wait_event.assert_called_once_with(ready)
        p.graphs.replay.assert_called_once_with(attention)
        p.model.prefill_batch.assert_not_called()
        self.assertEqual(step.device_views['prefill']['tokens'][:3].tolist(),[7,7,7])
        step.close()

    def test_load_handover_includes_prefill_without_capture_or_forward(self):
        manager=object.__new__(GraphManager)
        manager.entries={1:SimpleNamespace()}
        manager.prefill_graphs=SimpleNamespace(entries=[SimpleNamespace(graph=None),SimpleNamespace(graph=None)])
        manager.materialize_seconds={};manager._restore_started=time.perf_counter()
        outputs=[(object(),torch.zeros(1)),(object(),torch.ones(1)),(object(),torch.ones(1))]
        finish=Mock(side_effect=outputs)
        foundry=SimpleNamespace(CUDAGraph=SimpleNamespace(finish_one_graph_load=finish),stop_allocation_region=Mock())
        pending=SimpleNamespace(build_seconds=0.1)
        with patch.dict(sys.modules,foundry=foundry):manager._finish_restore_foundry(pending)
        self.assertEqual([c.args[1] for c in finish.call_args_list],[0,1,2])
        for entry,expected in zip(manager.prefill_graphs.entries,outputs[1:]):self.assertIs(entry.graph,expected[0])

    def test_graph_reset_precedes_all_leases_and_is_idempotent(self):
        events=[]
        owner=object.__new__(PrefillGraphs)
        owner.entries=[SimpleNamespace(name='prefill',graph=SimpleNamespace(reset=lambda:events.append('reset')))]
        resources=SimpleNamespace(unpin_graph=lambda _:events.append('resource-unpin'))
        owner.overlap=SimpleNamespace(arena=SimpleNamespace(unpin_graph=lambda _:events.append('arena-unpin')),
            step=SimpleNamespace(device=SimpleNamespace(unpin_graph=lambda _:events.append('step-unpin'))))
        owner.close(resources);owner.close(resources)
        self.assertEqual(events,['reset','resource-unpin','arena-unpin','step-unpin'])

    def test_requires_cumulative_preparation_and_independent_execution_storage(self):
        base=ParallelConfig('model',world_size=4,mode='load',archive='/archive',decode_fastpath=True,
            operator_resources=True,worker_prepare_overlap=True,prefill_decode_overlap=True)
        self.assertNotIn('prefill_graphs',base.compatibility())
        enabled=replace(base,prefill_graphs=True)
        self.assertTrue(enabled.compatibility()['prefill_graphs'])
        for override in ({'worker_prepare_overlap':False},{'prefill_decode_overlap':False},{'max_batch':256}):
            with self.assertRaises(ValueError):replace(enabled,**override)

    def test_tail_shapes_preserve_auto_backend_and_sampling_boundary(self):
        shapes=graph_shapes(SimpleNamespace(prefill_chunk_size=128,max_batch=64,block_size=16,prefill_tail_graphs=True,coalesce_prefill=False))
        self.assertEqual(shapes,((128,1),(192,2),(16,1),(32,2),(64,4),(80,5)))
        for batch in (1,2,4,5):
            self.assertEqual(graph_key((chunk(16),)*batch,shapes),(16*batch,batch))
            self.assertIsNone(graph_key((chunk(16,True),)+(chunk(16),)*(batch-1),shapes))
        self.assertIsNone(graph_key(tuple(chunk(n) for n in (65,4,4,4,3)),shapes))
        self.assertEqual(graph_key(tuple(chunk(n) for n in (64,4,4,4,4)),shapes),(80,5))
        with self.assertRaises(ValueError):ParallelConfig('model',prefill_tail_graphs=True)
        self.assertNotIn('prefill_tail_graphs',ParallelConfig('model').compatibility())


if __name__=='__main__':unittest.main()
