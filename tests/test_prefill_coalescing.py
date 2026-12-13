"""Cross-request coalescing preserves per-request chunks and decode priority."""
from dataclasses import replace
import unittest

from ember.scheduling.scheduler import Scheduler, Request, DeviceToken
from ember.distributed.config import ParallelConfig
from ember.graphs.prefill_graphs import graph_shapes, graph_key, PrefillGraphs


def config():
    return ParallelConfig('model',world_size=4,mode='save',archive='archive',max_batch=64,
        max_context=4096,decode_fastpath=True,operator_resources=True,
        worker_prepare_overlap=True,prefill_decode_overlap=True,prefill_graphs=True,
        prefill_tail_graphs=True,coalesce_prefill=True)


class PrefillCoalescingTests(unittest.TestCase):
    def scheduler(self):
        return Scheduler(max_batch=64,max_context=1024,block_size=16,num_blocks=512)

    def submit_prefills(self,s,count=8):
        for i in range(count):s.submit(Request(str(i),tuple(range(i*1000+10,i*1000+522)),8))

    def test_combines_existing_requests_without_changing_chunk_or_fairness(self):
        s=self.scheduler();self.submit_prefills(s)
        first=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=512)
        self.assertEqual(first.token_count,512)
        self.assertEqual([len(c.token_ids) for c in first.prefills],[128]*4)
        for c in first.prefills:s.complete_chunk(c,None)
        second=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=512)
        self.assertEqual([c.request_id for c in second.prefills],['4','5','6','7'])
        self.assertEqual(graph_key(first.prefills,graph_shapes(config())),(512,4))

    def test_ready_and_device_relay_decode_keep_original_budget(self):
        s=self.scheduler();s.submit(Request('decode',(3,),8))
        first=s.plan_iteration(token_budget=192,chunk_size=128)
        s.complete_chunk(first.prefills[0],7)
        self.submit_prefills(s)
        step=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=512)
        self.assertEqual([t.request_id for t in step.decode.tasks],['decode'])
        self.assertEqual(step.token_count,192)
        s.submit_decode(step.decode,0)
        for c in step.prefills:s.complete_chunk(c,None)
        step=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=512)
        self.assertIsInstance(step.decode.tasks[0].token_id,DeviceToken)
        self.assertEqual(step.token_count,192)

    def test_small_available_batch_runs_immediately(self):
        s=self.scheduler();self.submit_prefills(s,1)
        step=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=512)
        self.assertEqual(step.token_count,128)
        self.assertEqual(len(step.prefills),1)

    def test_capacity_archive_identity_and_seed_blocks_cover_large_graphs(self):
        c=config();baseline=replace(c,coalesce_prefill=False)
        self.assertEqual(c.prefill_capacity,512)
        self.assertEqual(baseline.prefill_capacity,192)
        self.assertNotIn('coalesce_prefill',baseline.compatibility())
        self.assertTrue(c.compatibility()['coalesce_prefill'])
        shapes=graph_shapes(c)
        self.assertTrue(all(x in shapes for x in ((256,2),(384,3),(512,4))))
        owner=object.__new__(PrefillGraphs);owner.prefill=type('Prefill',(),{'config':c})()
        chunks,tables=owner.seed(512,4)
        self.assertEqual(sum(len(x.token_ids) for x in chunks),512)
        self.assertEqual(max(b for table in tables for b in table)+1,32)
        with self.assertRaises(ValueError):ParallelConfig('model',coalesce_prefill=True)


if __name__=='__main__':unittest.main()
