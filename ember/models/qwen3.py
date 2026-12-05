"""Qwen3 structure on the shared dense decoder."""
from .dense import (DenseConfig, DenseForCausalLM, load_dense,
                    Attention, Backbone, DecoderLayer, MLP, RMSNorm, _rotate_half)


class Qwen3Config(DenseConfig):
    model_type = 'qwen3'
    rope_types = ('default',)
    default_theta = 1_000_000.0


class Qwen3ForCausalLM(DenseForCausalLM):
    pass


def load_qwen3(model_dir, **kwargs):
    return load_dense(model_dir, Qwen3Config.from_directory(model_dir), **kwargs)
