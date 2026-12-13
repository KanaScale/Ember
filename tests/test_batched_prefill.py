"""Ragged request isolation, RoPE offsets and selective logits on real CPU models."""
import unittest
import torch

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.models.tp_fastpath import ResidualBackbone
from ember.execution.prefill_attention import TorchBatchPrefill, batch_page_metadata
from ember.scheduling.scheduler import ChunkPlan, PageCopy


class BatchedPrefillTests(unittest.TestCase):
    def test_ragged_batch_matches_serial_with_existing_prefix_and_noncontiguous_pages(self):
        for residual in (False, True):
            torch.manual_seed(17)
            config = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.,
                attention_bias=False, tie_word_embeddings=False)
            model = Qwen3ForCausalLM(config).eval()
            if residual:
                model.model = ResidualBackbone(config)
                model.model.fused = False
            geometry = CacheGeometry(2, 12, 4, 2, 8)
            serial = PagedKVStore(geometry, device='cpu', dtype=torch.float32)
            batched = PagedKVStore(geometry, device='cpu', dtype=torch.float32)
            tokens = [(2, 3, 5, 7, 11), (13, 17, 19), (23, 29, 31, 37)]
            slots = [(4, 5, 6, 7, 20), (12, 13, 14), (28, 29, 30, 31)]
            starts = [2, 0, 1]
            chunks, expected = [], []
            with torch.inference_mode():
                for i, (ids, physical, start) in enumerate(zip(tokens, slots, starts)):
                    if start:
                        model.prefill_chunk(torch.tensor(ids[:start]), torch.tensor(physical[:start]),
                            torch.tensor([], dtype=torch.long), serial, sample=False)
                    chunks.append(ChunkPlan(str(i), start, ids[start:], physical[start:], physical[:start], i != 1))
                batched.key.copy_(serial.key)
                batched.value.copy_(serial.value)
                for chunk in chunks:
                    output = model.prefill_chunk(torch.tensor(chunk.token_ids), torch.tensor(chunk.write_slots),
                        torch.tensor(chunk.past_slots, dtype=torch.long), serial, sample=chunk.sample)
                    if output is not None:
                        expected.append(output)
                ids = torch.tensor([t for c in chunks for t in c.token_ids])
                positions = torch.tensor([p for c in chunks for p in range(c.start, c.start + len(c.token_ids))])
                physical = torch.tensor([p for c in chunks for p in c.write_slots])
                # One Q projection per layer over every token, not a model loop over requests.
                calls = []
                handle = model.model.layers[0].self_attn.q_proj.register_forward_hook(
                    lambda module, inputs, output: calls.append(inputs[0].shape[0]))
                actual = model.prefill_batch(ids, positions, physical, batched,
                    TorchBatchPrefill(chunks, 'cpu'), torch.tensor([2, 8]))
                handle.remove()
                self.assertEqual(calls, [9])
                torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(batched.key, serial.key, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(batched.value, serial.value, rtol=1e-4, atol=1e-5)
                before = batched.key[:, 4:7].clone()
                pointers = (batched.key.data_ptr(), batched.value.data_ptr())
                batched.copy_pages((PageCopy(1, 10, 3),))
                batched.key[:, 40:43].add_(100)
                torch.testing.assert_close(batched.key[:, 4:7], before)
                self.assertEqual(pointers, (batched.key.data_ptr(), batched.value.data_ptr()))
            self.assertEqual(batch_page_metadata(chunks, ((1, 5), (3,), (7,)), 4),
                             ((0, 3, 6, 9), (0, 2, 3, 4), (1, 5, 3, 7), (1, 3, 4)))
