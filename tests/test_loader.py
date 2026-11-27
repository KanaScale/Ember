"""Regression checks for Qwen3 tied checkpoint names on a CPU device."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM, load_qwen3


class Qwen3LoaderTests(unittest.TestCase):
    def test_tied_embedding_loads_from_either_checkpoint_key(self):
        config = Qwen3Config(
            vocab_size=48, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.0,
            attention_bias=False, tie_word_embeddings=True,
        )
        torch.manual_seed(11)
        source = Qwen3ForCausalLM(config)
        original = dict(source.named_parameters())
        for embedding_key in ("model.embed_tokens.weight", "lm_head.weight"):
            with self.subTest(embedding_key=embedding_key), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                raw_config = {"model_type": "qwen3", **config.__dict__}
                (directory / "config.json").write_text(json.dumps(raw_config))
                tensors = {
                    embedding_key if name == "model.embed_tokens.weight" else name:
                    parameter.detach().clone().contiguous()
                    for name, parameter in original.items()
                }
                save_file(tensors, directory / "model.safetensors")
                loaded = load_qwen3(directory, dtype=torch.float32, device="cpu")
                self.assertEqual(
                    loaded.lm_head.weight.data_ptr(),
                    loaded.model.embed_tokens.weight.data_ptr(),
                )
                for name, parameter in loaded.named_parameters():
                    self.assertTrue(torch.equal(parameter, original[name]), name)


if __name__ == "__main__":
    unittest.main()
