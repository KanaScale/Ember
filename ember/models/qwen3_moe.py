"""Qwen3 MoE configuration on Ember's paged decoder."""
from dataclasses import dataclass, replace

from .dense import DenseConfig


@dataclass(frozen=True)
class Qwen3MoeConfig(DenseConfig):
    model_type = 'qwen3_moe'
    rope_types = ('default',)
    default_theta = 1_000_000.0

    expert_format: str = ''
    expert_slots: tuple = ()
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, raw):
        plain = dict(raw)
        for key in ('num_experts', 'num_experts_per_tok', 'moe_intermediate_size'):
            plain.pop(key, None)
        config = super().from_dict(plain)
        experts = int(raw['num_experts'])
        top_k = int(raw['num_experts_per_tok'])
        width = int(raw['moe_intermediate_size'])
        step = int(raw.get('decoder_sparse_step', 1))
        if not (0 < top_k <= experts and width > 0 and step > 0):
            raise ValueError('invalid Qwen3 MoE expert layout')
        if raw.get('use_sliding_window'):
            raise ValueError('Qwen3 MoE sliding-window attention is not supported')
        mlp_only = tuple(int(i) for i in raw.get('mlp_only_layers', []))
        layout = raw.get('ember_experts')
        if layout is not None and layout != dict(version=1,format='int8',scale='bf16-output-row',zero=128):
            raise ValueError('unsupported expert layout')
        return replace(config, expert_format='int8' if layout else '',
                       num_experts=experts, num_experts_per_tok=top_k,
                       moe_intermediate_size=width,
                       norm_topk_prob=bool(raw.get('norm_topk_prob', False)),
                       decoder_sparse_step=step, mlp_only_layers=mlp_only)

    def sparse_layer(self, index):
        return index not in self.mlp_only_layers and (index + 1) % self.decoder_sparse_step == 0
