"""Compare EP4 with Ember's unsharded all-expert Qwen3 MoE execution."""
import json
import os
import sys

from runtime_real_ep_acceptance import MODEL, OUT, PROMPT, PYTHON, allocation, environment


if sys.argv[1:] != ['child']:
    allocation()
    env = environment()
    env['CUDA_VISIBLE_DEVICES'] = '4'
    os.execve(PYTHON, [PYTHON, __file__, 'child'], env)

import torch
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


reference = json.loads((OUT / 'hf_reference.json').read_text())
ep_logits = json.loads((OUT / 'teacher_logits.json').read_text())
context = reference['prompt_ids'] + reference['generated_ids'][:13]
config = ParallelConfig(model=str(MODEL), world_size=1, mode='eager',
                  max_batch=4, max_context=4096, block_size=16,
                  num_blocks=1025, prefill_chunk_size=128,
                  dtype='bfloat16', attention='flashinfer', timeout=1200)
engine = DistributedEngine(config, log_dir=OUT / 'single-expert-workers')
try:
    answer = engine.generate(PROMPT, 16)
    result = {'generated_ids': answer['token_ids'], 'contexts': {}}
    for chunk_size in (128, 0):
        logits = torch.tensor(engine.teacher_logits(context,
            prefill_chunk_size=chunk_size)[0]['logits'], dtype=torch.float32)
        ep = torch.tensor(ep_logits[str(chunk_size)], dtype=torch.float32)
        values, ids = torch.topk(logits, 5)
        delta = logits - ep
        result['contexts'][str(chunk_size)] = {
            'top_ids': ids.tolist(), 'top_scores': values.tolist(),
            'max_abs_vs_ep': float(delta.abs().max()),
            'relative_rmse_vs_ep': float(delta.square().mean().sqrt() /
                                         ep.square().mean().sqrt()),
        }
    (OUT / 'single_expert_reference.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
finally:
    engine.close()
