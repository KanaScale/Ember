"""Check that causal chunk attention preserves the full-prompt result and KV."""

import unittest

import torch

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM


class ChunkPrefillModelTests(unittest.TestCase):
    def test_chunk_sizes_match_full_prompt_across_kv_pages(self):
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=48, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.0,
            attention_bias=False, tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(config).eval()
        geometry = CacheGeometry(2, 8, 4, 2, 8)
        tokens = torch.tensor([2, 3, 5, 7, 11, 13, 17], dtype=torch.long)
        slots = torch.tensor([4, 5, 6, 7, 12, 13, 14], dtype=torch.long)
        full_cache = PagedKVStore(geometry, device="cpu", dtype=torch.float32)
        with torch.inference_mode():
            expected = model.prefill(tokens, slots, full_cache)
            for chunk_size in (1, 2, 3, 7):
                cache = PagedKVStore(geometry, device="cpu", dtype=torch.float32)
                actual = None
                for start in range(0, len(tokens), chunk_size):
                    end = min(start + chunk_size, len(tokens))
                    actual = model.prefill_chunk(
                        tokens[start:end], slots[start:end], slots[:start], cache,
                        sample=end == len(tokens),
                    )
                self.assertTrue(torch.allclose(actual, expected, atol=1e-4, rtol=1e-4))
                self.assertTrue(torch.allclose(cache.key[:, slots], full_cache.key[:, slots],
                                                atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(cache.value[:, slots], full_cache.value[:, slots],
                                                atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
