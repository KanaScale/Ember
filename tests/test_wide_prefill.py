from dataclasses import replace
import unittest
from tests.test_mixed_prefill_budget import config, mixed_scheduler
from ember.scheduling.scheduler import Scheduler,Request
from ember.execution.prefill_shapes import graph_shapes,graph_key


class WidePrefillTests(unittest.TestCase):
    def test_capacity_is_persisted_and_full_admitted_batch_has_exact_graph(self):
        old=config();new=replace(old,coalesce_requests=16)
        self.assertEqual(new.prefill_capacity,2048)
        self.assertNotIn('coalesce_requests',old.compatibility())
        self.assertEqual(new.compatibility()['coalesce_requests'],16)
        self.assertEqual(set(graph_shapes(new))-set(graph_shapes(old)),{(1024,8),(2048,16)})
        s=Scheduler(max_batch=64,max_context=1024,block_size=16,num_blocks=1024)
        for i in range(32):s.submit(Request(str(i),tuple(range(1000*i,1000*i+512)),8))
        first=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=new.prefill_capacity)
        self.assertEqual(graph_key(first.prefills,graph_shapes(new)),(2048,16))
        for c in first.prefills:s.complete_chunk(c,None)
        second=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=new.prefill_capacity)
        self.assertEqual([c.request_id for c in second.prefills],[str(i) for i in range(16,32)])

    def test_decode_budget_and_small_batch_remain_bounded(self):
        s=mixed_scheduler(1)
        step=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=2048)
        self.assertEqual(step.token_count,192)
        c=replace(config(),max_batch=6,coalesce_requests=16)
        self.assertEqual(c.prefill_capacity,768)
        self.assertIn((768,6),graph_shapes(c))
        with self.assertRaises(ValueError):replace(c,coalesce_requests=12)
