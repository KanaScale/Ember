"""Llama dense adapter: no Q/K norm, default or Llama 3.1 scaled RoPE."""
from dataclasses import dataclass
from .dense import DenseConfig, DenseForCausalLM, load_dense


@dataclass(frozen=True)
class LlamaConfig(DenseConfig):
    # The TP residual schedule retains small updates across decoder layers.
    residual_in_fp32 = True
    qk_norm: bool = False
    model_type = 'llama'
    rope_types = ('default', 'llama3')
    default_theta = 10000.0


class LlamaForCausalLM(DenseForCausalLM):
    pass


def load_llama(model_dir, **kwargs):
    return load_dense(model_dir, LlamaConfig.from_directory(model_dir), **kwargs)
