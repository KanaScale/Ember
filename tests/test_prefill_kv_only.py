import copy
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch

from ember.execution.prefill_attention import TorchBatchPrefill
from ember.scheduling.scheduler import ChunkPlan
from ember.distributed.config import ParallelConfig
from tests.test_activation_arena import model_for, cache_for


class PrefillKVOnlyTests(unittest.TestCase):
    def test_requires_fused_preparation_and_new_archive(self):
        base=ParallelConfig('model',world_size=4,decode_fastpath=True,operator_resources=True,
                      prefill_qkv_fusion=True)
        self.assertNotIn('prefill_kv_only',base.compatibility())
        self.assertTrue(replace(base,prefill_kv_only=True).compatibility()['prefill_kv_only'])
        with self.assertRaises(ValueError):replace(base,prefill_qkv_fusion=False,prefill_kv_only=True)

    @torch.inference_mode()
    def test_all_layer_kv_matches_then_mixed_sampling_and_decode_match(self):
        torch.manual_seed(132);torch.set_num_threads(1)
        baseline=model_for();candidate=copy.deepcopy(baseline)
        candidate.prefill_kv_only=True
        last=candidate.model.layers[-1];a=last.self_attn
        calls=[]
        def cpu_prepare(qkv,qw,kw,positions,slots,key,value,hq,hk,dim,eps,theta,*,kv_only=False):
            calls.append(kv_only)
            q,k,v=qkv.split(a.widths,dim=-1)
            q=a.q_norm(q.view(-1,hq,dim));k=a.k_norm(k.view(-1,hk,dim))
            q,k=a._rope(q,k,positions)
            key.index_copy_(0,slots,k);value.index_copy_(0,slots,v.view(-1,hk,dim))
            return q if not kv_only else q[:0]
        a.prefill_qkv_prepare=cpu_prepare
        caches=[cache_for(m) for m in (baseline,candidate)]
        with patch.object(last.mlp,'forward',wraps=last.mlp.forward) as mlp, \
             patch.object(a,'_paged_attention',wraps=a._paged_attention) as attention:
            for step in range(3):
                chunks=tuple(ChunkPlan(str(i),step*2,(i+1,step+3),
                    tuple(range(base+step*2,base+step*2+2)),tuple(range(base,base+step*2)),
                    step==2 and i==0) for i,base in enumerate((4,12)))
                ids=torch.tensor([t for c in chunks for t in c.token_ids])
                positions=torch.tensor([p for c in chunks for p in range(c.start,c.start+2)])
                slots=torch.tensor([s for c in chunks for s in c.write_slots])
                rows=torch.tensor([1] if step==2 else [],dtype=torch.long)
                outputs=[m.prefill_batch(ids,positions,slots,cache,TorchBatchPrefill(chunks,'cpu'),rows)
                         for m,cache in zip((baseline,candidate),caches)]
                for kind in ('key','value'):
                    torch.testing.assert_close(getattr(caches[0],kind),getattr(caches[1],kind),rtol=0,atol=0)
                if step<2:
                    self.assertEqual(outputs,[None,None]);self.assertEqual(mlp.call_count,0)
                    self.assertEqual(attention.call_count,0)
                else:
                    torch.testing.assert_close(*outputs,rtol=0,atol=0)
                    self.assertEqual(mlp.call_count,1);self.assertEqual(attention.call_count,1)
            self.assertEqual(calls,[True,True,False])
        slots=torch.tensor([10,18]);contexts=torch.stack((torch.arange(4,11),torch.arange(12,19)))
        outputs=[m(torch.tensor([5,7]),torch.tensor([6,6]),slots,contexts,torch.tensor([7,7]),cache)
                 for m,cache in zip((baseline,candidate),caches)]
        torch.testing.assert_close(*outputs,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
