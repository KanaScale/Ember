"""CPU-only timing of TP model metadata construction for one Qwen3 rank."""
import json
import sys
import time

import torch

from ember.models.qwen3 import Qwen3Config
from ember.models.dense_tp import build_tp_model


class Collective:
    rank = 0
    world_size = 4


def run(config, *, prewarm):
    warmed = 0.0
    if prewarm:
        started = time.perf_counter()
        with torch.device('meta'):
            torch.nn.Linear(4, 4)
            torch.nn.Embedding(4, 4)
        warmed = time.perf_counter() - started
    started = time.perf_counter()
    with torch.device('meta'):
        model = build_tp_model(config, Collective(), optimized=True,
                               fused_kernels=True, decode_fastpath=True)
    built = time.perf_counter()
    model = model.to(dtype=torch.bfloat16)
    return {'prewarm_seconds': warmed, 'build_seconds': built-started,
            'parameter_count': len(dict(model.named_parameters()))}


if __name__ == '__main__':
    torch.set_num_threads(4)
    config = Qwen3Config.from_directory('/home/kanascale/models/Qwen3-32B')
    print(json.dumps(run(config, prewarm='--prewarm' in sys.argv)))
