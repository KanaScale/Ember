"""One mixed forward preserves paged histories and resolves device futures."""
from dataclasses import replace
import unittest
import torch

from ember.execution.mixed_forward import mixed_chunks
from ember.scheduling.scheduler import ChunkPlan, DeviceToken, StepPlan, TokenTask
from ember.execution.prefill_attention import batch_page_metadata, TorchBatchPrefill
from ember.scheduling.token_relay import TokenRelay
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from tests.test_step_resources import make
from tests.test_mixed_prefill_budget import config


class MixedForwardTests(unittest.TestCase):
    def test_only_candidate_packets_use_decode_buckets_and_output_is_exact(self):
        from types import SimpleNamespace
        from ember.models.tp_fastpath import VocabHead
        seen=[]
        def gather(value):
            seen.append(tuple(value.shape))
            return torch.stack([value] * 4)
        head=VocabHead(8,16,bias=False)
        head.vocab_size=64
        head.collective=SimpleNamespace(rank=0,all_gather=gather)
        projection_rows=[]
        original=torch.nn.functional.linear
        from unittest.mock import patch
        def project(hidden,weight):
            projection_rows.append(hidden.shape[0])
            return original(hidden,weight)
        for count in (1,3,5,7,8,9,10,13,16,63,64):
            hidden=torch.randn(count,8)
            expected=head.greedy(hidden)
            with patch('ember.models.tp_fastpath.F.linear',project):
                actual=head.greedy(hidden,bucket_candidates=True)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertEqual(seen[-1],(1 << (count-1).bit_length(),4))
            self.assertEqual(projection_rows[-1],count)

    def test_runtime_option_keeps_archive_identity_and_bounds_combined_rows(self):
        original = replace(config(), prefill_token_relay=True)
        candidate = replace(original, mixed_forward=True)
        self.assertEqual(candidate.compatibility(), original.compatibility())
        self.assertEqual(candidate.prefill_capacity, original.prefill_capacity)
        with self.assertRaises(ValueError):
            replace(candidate, prefill_token_relay=False)
        with self.assertRaises(ValueError):
            replace(candidate, mixed_prefill_tokens=512)

    def test_mixed_model_matches_serial_logits_and_kv_with_relay_input(self):
        torch.manual_seed(47)
        cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.,
            attention_bias=False, tie_word_embeddings=False)
        model = Qwen3ForCausalLM(cfg).eval()
        geometry = CacheGeometry(2, 12, 4, 2, 8)
        serial = PagedKVStore(geometry, device='cpu', dtype=torch.float32)
        batched = PagedKVStore(geometry, device='cpu', dtype=torch.float32)
        resources = make()
        relay = TokenRelay(4, 0, device='cpu')
        relay.values[5] = 7
        plan = StepPlan((TokenTask('d', DeviceToken(5, 1), 2, 6, (), 3, True, (1,)),))
        prefill = ChunkPlan('p', 1, (13,17,19), (13,14,15), (12,), True)
        chunks = mixed_chunks(plan, (prefill,))
        self.assertEqual(batch_page_metadata(chunks, ((1,), (3,)), 4),
                         ((0,1,4),(0,1,2),(1,3),(3,4)))
        with torch.inference_mode():
            for ids, slots in [([2,3],[4,5]),([11],[12])]:
                model.prefill_chunk(torch.tensor(ids),torch.tensor(slots),torch.tensor([],dtype=torch.long),serial,sample=False)
            batched.key.copy_(serial.key);batched.value.copy_(serial.value)
            expected=[]
            for ids,slots,past in [([7],[6],[4,5]),([13,17,19],[13,14,15],[12])]:
                expected.append(model.prefill_chunk(torch.tensor(ids),torch.tensor(slots),torch.tensor(past),serial,sample=True))
            tokens,positions,slots,rows,_=resources.prefill_inputs(chunks,sample=True)
            self.assertEqual(tokens.tolist(),[0,13,17,19])
            relay.resolve_token_ids(tokens,plan)
            self.assertEqual(tokens.tolist(),[7,13,17,19])
            self.assertEqual(rows.tolist(),[0,3])
            cpu_chunks=(replace(chunks[0],past_slots=(4,5)),chunks[1])
            actual=model.prefill_batch(tokens,positions,slots,batched,TorchBatchPrefill(cpu_chunks,'cpu'),rows)
            torch.testing.assert_close(actual,torch.stack(expected),rtol=1e-4,atol=1e-4)
            torch.testing.assert_close(batched.key,serial.key,rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(batched.value,serial.value,rtol=1e-4,atol=1e-5)
            self.assertEqual(relay.copied_tokens,1)
        resources.close()


if __name__ == '__main__':unittest.main()
