"""Build a small unquantized Qwen3 MoE checkpoint for full Ember lifecycle tests."""
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ember.models.dense_tp import build_tp_model
from ember.models.qwen3_moe import Qwen3MoeConfig


class Rank:
    rank = 0
    world_size = 1


root = Path('/home/kanascale/Ember/experiments/runs/ep-fixture-20261210/model')
root.mkdir(parents=True, exist_ok=True)
raw = dict(model_type='qwen3_moe', architectures=['Qwen3MoeForCausalLM'],
           vocab_size=32, hidden_size=256, intermediate_size=512,
           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
           head_dim=64, num_experts=8, num_experts_per_tok=2,
           moe_intermediate_size=64, norm_topk_prob=True,
           decoder_sparse_step=1, rms_norm_eps=1e-6, rope_theta=1e6,
           tie_word_embeddings=False, attention_bias=False, eos_token_id=None)
(root / 'config.json').write_text(json.dumps(raw), encoding='utf-8')
with torch.device('meta'):
    model = build_tp_model(Qwen3MoeConfig.from_dict(raw), Rank(), optimized=True,
                           fused_kernels=False, decode_fastpath=False)
torch.manual_seed(9)
tensors = {}
for name, parameter in model.named_parameters():
    shape = tuple(parameter.shape)
    if name.endswith('norm.weight'):
        value = torch.ones(shape, dtype=torch.bfloat16)
    else:
        value = (torch.randn(shape) * .02).to(torch.bfloat16)
    if '.qkv_proj.weight' in name:
        prefix = name.replace('.qkv_proj.weight', '')
        for part, segment in zip(('q', 'k', 'v'), value.split((256, 256, 256))):
            tensors[f'{prefix}.{part}_proj.weight'] = segment.contiguous()
    elif '.mlp.experts.gate_up_proj' in name:
        prefix = name.replace('.experts.gate_up_proj', '.experts')
        for expert, bank in enumerate(value):
            gate, up = bank.chunk(2, dim=0)
            tensors[f'{prefix}.{expert}.gate_proj.weight'] = gate.contiguous()
            tensors[f'{prefix}.{expert}.up_proj.weight'] = up.contiguous()
    elif '.mlp.experts.down_proj' in name:
        prefix = name.replace('.experts.down_proj', '.experts')
        for expert, bank in enumerate(value):
            tensors[f'{prefix}.{expert}.down_proj.weight'] = bank.contiguous()
    else:
        tensors[name] = value.contiguous()
save_file(tensors, root / 'model.safetensors')
print(dict(path=str(root), tensors=len(tensors)), flush=True)
