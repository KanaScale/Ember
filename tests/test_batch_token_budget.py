from dataclasses import replace
import unittest

from ember.scheduler import Scheduler, Request, DeviceToken
from ember.mixed_forward import mixed_chunks
from ember.prefill_attention import batch_page_metadata
from tests.test_mixed_prefill_budget import config
from tests import test_dynamic_scheduling as dynamic


class BatchTokenBudgetTests(unittest.TestCase):
    def scheduler(self):
        s=Scheduler(max_batch=64,max_context=4096,block_size=16,num_blocks=1024)
        for i in range(16):
            s.submit(Request(str(i),tuple(range(i*1000,i*1000+512)),128))
        return s

    def plan(self,s):
        return s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=2048,
                                batch_token_budget=2048)

    def test_full_prompts_and_decode_share_exact_total_budget(self):
        s=self.scheduler();first=self.plan(s)
        self.assertEqual([len(c.token_ids) for c in first.prefills],[512]*4)
        self.assertTrue(all(c.sample for c in first.prefills))
        self.assertEqual(first.token_count,2048)
        for c in first.prefills:s.complete_chunk(c,7)
        second=self.plan(s)
        self.assertEqual([t.request_id for t in second.decode.tasks],['0','1','2','3'])
        self.assertEqual([c.request_id for c in second.prefills],['4','5','6','7'])
        self.assertEqual([len(c.token_ids) for c in second.prefills],[512,512,512,508])
        self.assertEqual(second.token_count,2048)
        chunks=mixed_chunks(second.decode,second.prefills)
        tables=tuple(s.get(c.request_id).blocks for c in chunks)
        qo,kv,indices,last=batch_page_metadata(chunks,tables,16)
        self.assertEqual(qo,(0,1,2,3,4,516,1028,1540,2048))
        self.assertEqual(last[-1],12)
        s.submit_decode(second.decode,0)
        for c in second.prefills:s.complete_chunk(c,7 if c.sample else None)
        third=self.plan(s)
        self.assertIsInstance(third.decode.tasks[0].token_id,DeviceToken)
        self.assertEqual(third.prefills[0].request_id,'7')
        self.assertEqual(third.prefills[0].start,508)
        self.assertEqual(len(third.prefills[0].token_ids),4)
        self.assertEqual(third.token_count,2048)

    def test_disabled_policy_preserves_existing_chunk_round_robin(self):
        s=self.scheduler()
        p=s.plan_iteration(token_budget=192,chunk_size=128,coalesce_tokens=2048)
        self.assertEqual([len(c.token_ids) for c in p.prefills],[128]*16)

    def test_long_request_is_bounded_by_batch_and_short_request_does_not_wait_to_fill(self):
        s=Scheduler(max_batch=4,max_context=4096,block_size=16,num_blocks=512)
        s.submit(Request('long',tuple(range(3000)),1))
        first=self.plan(s)
        self.assertEqual([len(c.token_ids) for c in first.prefills],[2048])
        s.complete_chunk(first.prefills[0],None)
        second=self.plan(s)
        self.assertEqual([len(c.token_ids) for c in second.prefills],[952])
        s.complete_chunk(second.prefills[0],7)
        self.assertFalse(s.has_work)

    def test_policy_uses_existing_storage_and_archive(self):
        base=replace(config(),coalesce_requests=16,prefill_token_relay=True)
        candidate=replace(base,mixed_forward=True,batch_token_budget=2048)
        self.assertEqual(candidate.compatibility(),base.compatibility())
        self.assertEqual(candidate.prefill_capacity,base.prefill_capacity)
        for changes in ({'batch_token_budget':2049},{'batch_token_budget':-1},
                        {'batch_token_budget':32},{'mixed_forward':False},
                        {'mixed_prefill_tokens':512},{'prefill_token_relay':False}):
            with self.assertRaises(ValueError):replace(candidate,**changes)

    def test_page_pressure_prefix_cow_recomputation_and_completion(self):
        oracle=dynamic.DynamicSchedulingTests()
        for seed in range(10):
            oracle.run_workload(seed,3,coalesce_tokens=12,batch_token_budget=12)


if __name__=='__main__':unittest.main()
