"""Independent Transformers CPU oracle; no downloaded checkpoint or CUDA needed."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import LlamaConfig as HFConfig, LlamaForCausalLM as HFModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from ember.models.llama import LlamaConfig, load_llama
from ember.models.dense_tp import allocate_dense_tp, fill_dense_tp_weights, load_dense_tp, PackedAttention
from ember.models.rope import rope_frequencies
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.scheduling.scheduler import ChunkPlan, PageCopy
from ember.execution.prefill_attention import TorchBatchPrefill
from ember.models.adapter import model_adapter, validate_model_execution
from ember.distributed.config import ParallelConfig
from tests.test_qwen3_tp import CPUCollective


SCALING = dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0,
               high_freq_factor=4.0, original_max_position_embeddings=8192)


def fixture(directory, *, scaled=True):
    torch.manual_seed(971)
    config = HFConfig(vocab_size=53, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4,
        max_position_embeddings=131072, rope_theta=500000., rms_norm_eps=1e-5,
        attention_bias=False, mlp_bias=False, tie_word_embeddings=False,
        rope_scaling=SCALING if scaled else None)
    config._attn_implementation = 'eager'
    reference = HFModel(config).eval()
    reference.save_pretrained(directory, safe_serialization=True)
    return reference


def cache_for(model):
    c = model.config
    return PagedKVStore(CacheGeometry(c.num_hidden_layers, 12, 4,
        c.num_key_value_heads, c.head_dim), device='cpu', dtype=torch.float32)


def compare_decode(model, reference):
    cache = cache_for(model)
    ids = torch.tensor([[1, 5, 7, 11, 13], [3, 9, 15, 17, 19]])
    # Large positions exercise scaled RoPE without allocating a long KV cache.
    positions = torch.tensor([[0, 8191, 8192, 32768, 65535]] * 2)
    slots = [[4, 5, 6, 7, 20], [12, 13, 14, 15, 28]]
    with torch.inference_mode():
        # HF infers packed-sequence boundaries from discontinuous position IDs.
        # This fixture is one causal sequence with deliberately offset RoPE IDs.
        mask = torch.zeros(2, 1, 5, 5).masked_fill(
            ~torch.ones(5, 5, dtype=torch.bool).tril(), float('-inf'))
        expected = reference(ids, position_ids=positions, attention_mask=mask, use_cache=False).logits
        for step in range(ids.shape[1]):
            actual = model(ids[:, step], positions[:, step],
                torch.tensor([s[step] for s in slots]),
                torch.tensor([s[:step+1] for s in slots]),
                torch.tensor([step+1]*2), cache)
            torch.testing.assert_close(actual, expected[:, step], rtol=2e-5, atol=2e-6)


def compare_ragged_prefill(model, reference):
    cache = cache_for(model)
    ids = [(1, 3, 5, 7, 9), (2, 4, 6), (1, 3, 8, 10)]
    slots = [(4, 5, 6, 7, 20), (12, 13, 14), (28, 29, 30, 31)]
    with torch.inference_mode():
        # Two requests share two tokens, then diverge through a real page copy.
        model.prefill_chunk(torch.tensor(ids[0][:2]), torch.tensor(slots[0][:2]),
            torch.tensor([], dtype=torch.long), cache, sample=False)
        source_key = cache.key[:, 4:6].clone()
        source_value = cache.value[:, 4:6].clone()
        cache.copy_pages((PageCopy(1, 7, 2),))
        starts = (2, 0, 2)
        chunks = tuple(ChunkPlan(str(i), start, tokens[start:], physical[start:],
                                physical[:start], True)
                       for i, (tokens, physical, start) in enumerate(zip(ids, slots, starts)))
        rows, total = [], 0
        for c in chunks:
            total += len(c.token_ids)
            rows.append(total-1)
        actual = model.prefill_batch(
            torch.tensor([t for c in chunks for t in c.token_ids]),
            torch.tensor([p for c in chunks for p in range(c.start, c.start+len(c.token_ids))]),
            torch.tensor([s for c in chunks for s in c.write_slots]), cache,
            TorchBatchPrefill(chunks, 'cpu'), torch.tensor(rows))
        expected = torch.stack([reference(torch.tensor([tokens]), use_cache=False).logits[0, -1]
                                for tokens in ids])
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(cache.key[:, 4:6], source_key, rtol=0, atol=0)
        torch.testing.assert_close(cache.value[:, 4:6], source_value, rtol=0, atol=0)


def compare_rank(rank, world, directory, rendezvous, fastpath):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=Path(rendezvous).as_uri(), rank=rank, world_size=world)
    try:
        config = LlamaConfig.from_directory(directory)
        model = load_dense_tp(directory, config, CPUCollective(rank, world),
            device='cpu', dtype=torch.float32, decode_fastpath=fastpath)
        reference = HFModel.from_pretrained(directory, local_files_only=True,
            dtype=torch.float32, attn_implementation='eager').eval()
        compare_decode(model, reference)
        compare_ragged_prefill(model, reference)
    finally:
        dist.destroy_process_group()


class LlamaTests(unittest.TestCase):
    def test_default_and_scaled_model_match_independent_reference(self):
        for scaled in (False, True):
            with self.subTest(scaled=scaled), tempfile.TemporaryDirectory() as directory:
                reference = fixture(directory, scaled=scaled)
                model = load_llama(directory, device='cpu', dtype=torch.float32)
                self.assertFalse(any('q_norm' in n or 'k_norm' in n for n, _ in model.named_parameters()))
                compare_decode(model, reference)
                compare_ragged_prefill(model, reference)

    def test_tp2_tp4_packed_and_vocab_sharded_match_transformers(self):
        for world, fastpath in ((2, False), (4, True)):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as directory:
                fixture(directory)
                mp.spawn(compare_rank, args=(world, directory, str(Path(directory)/'rendezvous'), fastpath),
                         nprocs=world, join=True)

    def test_rope_matches_reference_and_materialization_preserves_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = fixture(directory)
            config = LlamaConfig.from_directory(directory)
            expected = LlamaRotaryEmbedding(reference.config).inv_freq
            torch.testing.assert_close(rope_frequencies(config), expected, rtol=1e-6, atol=0)
            unscaled = rope_frequencies(replace(config, rope_scaling=None))
            self.assertTrue(torch.any(expected == unscaled))
            self.assertTrue(torch.any(expected < unscaled))
            model = allocate_dense_tp(config, CPUCollective(0, 4), device='cpu', dtype=torch.bfloat16,
                                      decode_fastpath=True)
            pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
            frequencies = [layer.self_attn.inv_freq.data_ptr() for layer in model.model.layers]
            fill_dense_tp_weights(directory, model, CPUCollective(0, 4), decode_fastpath=True)
            self.assertEqual(pointers, {n: p.data_ptr() for n, p in model.named_parameters()})
            self.assertEqual(frequencies, [layer.self_attn.inv_freq.data_ptr() for layer in model.model.layers])
            for layer in model.model.layers:
                self.assertEqual(layer.self_attn.inv_freq.dtype, torch.float32)
                torch.testing.assert_close(layer.self_attn.inv_freq, expected, rtol=1e-6, atol=0)
            # A scaled model must not call the default-only FlashInfer rope entry.
            packed = PackedAttention(config, fused=True)
            q, k = torch.randn(3, 8, 8), torch.randn(3, 4, 8)
            actual = packed._rope(q, k, torch.tensor([0, 8192, 65535]))
            packed.fused = False
            wanted = packed._rope(q, k, torch.tensor([0, 8192, 65535]))
            for a, b in zip(actual, wanted):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_adapter_and_model_capability_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture(directory)
            raw = json.loads((Path(directory)/'config.json').read_text())
            config = ParallelConfig(directory, world_size=4, mode='load', archive='/archive', decode_fastpath=True)
            adapter = model_adapter(config, raw)
            self.assertIsInstance(adapter.config, LlamaConfig)
            self.assertFalse(config.uses_init_plan)
            with self.assertRaisesRegex(ValueError, 'Q/K normalization'):
                validate_model_execution(replace(config, decode_fusion=True), raw)


if __name__ == '__main__':
    unittest.main()
