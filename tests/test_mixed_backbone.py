"""Exact mixed dispatch, dynamic sample rows and archive compatibility."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from ember.execution.execution_plan import PrefillExecutionPlan
from ember.graphs.prefill_graphs import PrefillGraphEntry
from ember.distributed.config import ParallelConfig
from tests.test_prefill_graphs import chunk
from tests.test_step_resources import make


class MixedBackboneTests(TestCase):
    def test_opt_in_alters_only_new_archive_identity(self):
        base=ParallelConfig('model',world_size=4,mode='load',archive='/archive',max_batch=64,max_context=4096,
            decode_fastpath=True,operator_resources=True,worker_prepare_overlap=True,
            prefill_graphs=True,prefill_decode_overlap=True,prefill_chunk_size=128,
            prefill_token_relay=True,mixed_forward=True)
        self.assertNotIn('mixed_backbone',base.compatibility())
        cfg=replace(base,mixed_backbone='62x32:fa2')
        self.assertEqual(cfg.compatibility()['mixed_backbone'],'62x32:fa2')
        for args in (dict(mixed_forward=False),dict(prefill_graphs=False),dict(mixed_backbone='62x32:fa3'),
                     dict(mixed_backbone='65x32:fa2'),dict(mixed_backbone='31x32:fa2')):
            with self.assertRaises(ValueError):
                replace(cfg,**args)

    def test_eager_layout_must_match_before_metadata_rebind(self):
        w=SimpleNamespace(_backend='fa2',_plan_info=[76,62,0,16],indices=torch.arange(5))
        fixed=torch.full((8,),-1)
        entry=PrefillGraphEntry('test',(62,32),SimpleNamespace(wrapper=w),(),(),mixed=True,
                                 layout=tuple(w._plan_info),buffers={'indices':fixed})
        self.assertIsNone(entry.bind_mixed((61,32)))
        w._plan_info[3]=128
        self.assertIsNone(entry.bind_mixed((62,32)))
        w._plan_info[3]=16
        w._backend='fa3'
        self.assertIsNone(entry.bind_mixed((62,32)))
        self.assertTrue((fixed==-1).all())
        w._backend='fa2'
        self.assertIs(entry.bind_mixed((62,32)),entry)
        self.assertIs(w.indices,fixed)
        self.assertEqual(fixed.tolist(),[0,1,2,3,4,-1,-1,-1])

    def test_replay_before_dynamic_projection(self):
        p=object.__new__(PrefillExecutionPlan)
        p.step_resources=make()
        self.addCleanup(p.step_resources.close)
        p.stream=Mock()
        p.output_scope=nullcontext
        p.model=Mock()
        p.config=Mock()
        p.graphs=Mock()
        p.greedy_output=p.distributed_output=True
        relay,decode=Mock(),object()
        hidden=torch.arange(8).view(4,2)
        def replay(_):
            relay.resolve_token_ids.assert_called_once()
            return hidden
        p.graphs.replay.side_effect=replay
        for sample,indices in ((False,[0]),(True,[0,3])):
            relay.reset_mock()
            chunks=(chunk(1,True),chunk(3,sample))
            packet=p.step_resources.prepare_prefill(chunks,sample=True)
            prepared=(SimpleNamespace(graph_entry=object()),packet,object())
            with patch('torch.cuda.stream',return_value=nullcontext()):
                out=p.batch(chunks,(),prepared=prepared,token_relay=relay,mixed_decode=decode)
            self.assertIs(out,p.model._project.return_value)
            call=p.model._project.call_args
            torch.testing.assert_close(call.args[0],hidden[indices])
            self.assertTrue(call.args[1] and call.kwargs['bucket_candidates'])
            p.model.prefill_batch.assert_not_called()
