"""Check official Qwen3 MoE checkpoint keys against Ember's parameter layout."""
import json
from pathlib import Path

import torch

from ember.models.dense_tp import build_tp_model, expected_checkpoint_tensors
from ember.models.qwen3_moe import Qwen3MoeConfig


class Rank:
    rank = 0
    world_size = 4


root = Path('/home/kanascale/models/Qwen3-30B-A3B')
config = Qwen3MoeConfig.from_directory(root)
with torch.device('meta'):
    model = build_tp_model(config, Rank(), optimized=True, fused_kernels=False,
                           decode_fastpath=True)
expected = expected_checkpoint_tensors(model)
actual = set(json.loads((root / 'model.safetensors.index.json').read_text())['weight_map'])
missing = sorted(expected - actual)
extra = sorted(actual - expected)
print(dict(model_type=config.model_type, expected=len(expected), checkpoint=len(actual),
           missing=missing[:8], extra=extra[:8]), flush=True)
assert not missing and not extra
