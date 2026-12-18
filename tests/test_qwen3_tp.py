"""Actual multiprocess CPU reductions against the unsharded model oracle."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.qwen3 import Qwen3Config, load_qwen3, Qwen3ForCausalLM
from ember.models.qwen3_tp import allocate_qwen3_tp, fill_qwen3_tp_weights, load_qwen3_tp, local_config, shard_bounds


class CPUCollective:
    def __init__(self, rank, world_size):
        self.rank, self.world_size = rank, world_size

    def all_reduce(self, value):
        dist.all_reduce(value)
        return value

    def linear_reduce(self, value, weight):
        return self.all_reduce(torch.nn.functional.linear(value, weight))

    def all_gather(self, value):
        outputs = [torch.empty_like(value) for _ in range(self.world_size)]
        dist.all_gather(outputs, value)
        return torch.stack(outputs)

    full_logits = all_gather


def compare_rank(rank, world, directory, init_file, fastpath=False, activation_arena=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=world)
    try:
        tp = load_qwen3_tp(directory, CPUCollective(rank, world), device="cpu", dtype=torch.float32,
                           decode_fastpath=fastpath)
        arena = None
        if activation_arena:
            from ember.resources.activation_arena import ActivationArena
            from tests.test_resource_schema import scope
            arena = ActivationArena(tp, 8, scope())
        reference = load_qwen3(directory, device="cpu", dtype=torch.float32)
        def cache_for(model):
            c = model.config
            return PagedKVStore(CacheGeometry(c.num_hidden_layers, 4, 4, c.num_key_value_heads, c.head_dim),
                                device="cpu", dtype=torch.float32)
        tp_cache, ref_cache = cache_for(tp), cache_for(reference)
        with torch.inference_mode():
            for step in range(5):
                tokens = torch.tensor([(step * 11) % tp.config.vocab_size,
                                       (step * 7 + 31) % tp.config.vocab_size])
                positions = torch.tensor([step, step])
                slots = torch.tensor([step + 4, step + 9])
                contexts = torch.tensor([list(range(4, step + 5)), list(range(9, step + 10))])
                lengths = torch.tensor([step + 1] * 2)
                expected = reference(tokens, positions, slots, contexts, lengths, ref_cache)
                actual = tp(tokens, positions, slots, contexts, lengths, tp_cache)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                assert actual.shape[-1] == tp.config.vocab_size
                if fastpath:
                    selected = tp(tokens, positions, slots, contexts, lengths, tp_cache, greedy=True)
                    torch.testing.assert_close(selected, actual.argmax(dim=-1), rtol=0, atol=0)
            # Packed rank-local QKV and gate/up must also preserve causal
            # multi-token prefill, including continuation across KV pages.
            tp_cache, ref_cache = cache_for(tp), cache_for(reference)
            tokens = torch.tensor([1, 3, 5, 7, 9, 11, 13])
            slots = torch.tensor([4, 5, 6, 7, 12, 13, 14])
            expected = reference.prefill(tokens, slots, ref_cache)
            for start, end in ((0, 3), (3, 7)):
                actual = tp.prefill_chunk(tokens[start:end], slots[start:end], slots[:start],
                                         tp_cache, sample=end == len(tokens))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            if fastpath:
                selected = tp.prefill_chunk(tokens[3:7], slots[3:7], slots[:3], tp_cache,
                                           sample=True, greedy=True)
                torch.testing.assert_close(selected, actual.argmax(-1), rtol=0, atol=0)
        if arena is not None:
            arena.close()
    finally:
        dist.destroy_process_group()


class Qwen3TPTests(unittest.TestCase):
    def test_split_weight_fill_preserves_all_parameter_storage(self):
        for fastpath, tied in ((False, False), (True, True)):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = Qwen3Config(48, 32, 64, 2, 4, 4, 8, 1e-6, 10000.0, True, tied)
                model = Qwen3ForCausalLM(config)
                (root/'config.json').write_text(json.dumps({'model_type': 'qwen3', **asdict(config)}))
                save_file({n: v.detach().contiguous() for n,v in model.named_parameters()},
                          root/'model.safetensors')
                collective = CPUCollective(0, 4)
                candidate = allocate_qwen3_tp(root, collective, device='cpu', dtype=torch.float32,
                                              decode_fastpath=fastpath)
                pointers = {n:v.data_ptr() for n,v in candidate.named_parameters()}
                fill_qwen3_tp_weights(root, candidate, collective, decode_fastpath=fastpath)
                self.assertEqual(pointers, {n:v.data_ptr() for n,v in candidate.named_parameters()})
                reference = load_qwen3_tp(root, collective, device='cpu', dtype=torch.float32,
                                          decode_fastpath=fastpath)
                for name,value in candidate.state_dict().items():
                    torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)

    def test_tp2_tp4_match_unsharded_multistep_model(self):
        for world, tied in ((2, False), (4, True)):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = Qwen3Config(48, 32, 64, 2, 4, 4, 8, 1e-6, 10000.0, True, tied)
                torch.manual_seed(123)
                model = Qwen3ForCausalLM(config)
                (root / "config.json").write_text(json.dumps({"model_type": "qwen3", **asdict(config)}))
                save_file({name: value.detach().contiguous() for name, value in model.named_parameters()},
                          root / "model.safetensors")
                mp.spawn(compare_rank, args=(world, str(root), str(root / "rendezvous")), nprocs=world, join=True)

    def test_fastpath_vocab_residual_tp2_tp4_and_padding(self):
        for world, tied, vocab in ((2, False, 48), (4, True, 53), (4, False, 19)):
            with self.subTest(world=world, tied=tied, vocab=vocab), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = Qwen3Config(vocab, 32, 64, 3, 4, 4, 8, 1e-6, 10000.0, True, tied)
                torch.manual_seed(321)
                model = Qwen3ForCausalLM(config)
                (root / "config.json").write_text(json.dumps({"model_type": "qwen3", **asdict(config)}))
                save_file({name: value.detach().contiguous() for name, value in model.named_parameters()},
                          root / "model.safetensors")
                mp.spawn(compare_rank, args=(world, str(root), str(root / "rendezvous"), True),
                         nprocs=world, join=True)

    def test_unsupported_partition_is_rejected(self):
        config = Qwen3Config(48, 32, 64, 2, 4, 2, 8, 1e-6, 10000.0, False, False)
        local = local_config(config, 4)
        self.assertEqual((local.num_attention_heads,local.num_key_value_heads),(1,1))
        from ember.weights.hybrid_slices import ranges
        for rank,head in enumerate((0,0,1,1)):
            name = 'model.layers.0.self_attn.k_proj.weight'
            part = shard_bounds(name,(16,32),rank,4,local)
            self.assertEqual(part[0],slice(head*8,head*8+8))
            self.assertEqual(ranges(name,(16,32),vars(config),rank,4),[0,[[head*8,head*8+8]]])
        with self.assertRaises(ValueError):
            local_config(config, 3)
        with self.assertRaises(ValueError):
            shard_bounds("model.layers.0.self_attn.q_proj.weight", (31, 32), 0, 2)


if __name__ == "__main__":
    unittest.main()
