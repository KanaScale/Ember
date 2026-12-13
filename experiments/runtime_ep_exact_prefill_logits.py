"""Compare candidate EP and HF BF16 logits at one fixed shared context."""
import json
import os
from pathlib import Path
import sys

from runtime_ep_cute_cache_acceptance import MODEL, PYTHON, allocation, environment


if sys.argv[1:] != ['child']:
    allocation()
    env = environment()
    env.pop('CUTE_DSL_CACHE_DIR', None)
    os.execve(PYTHON, [PYTHON, __file__, 'child'], env)

import torch
from transformers import AutoModelForCausalLM

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-exact-prefill-logits-20261211'
BASE = ROOT / 'experiments/runs/ep-real-qwen3-30b-a3b-20261211'
ARCHIVE = ROOT / 'experiments/runs/ep-exact-prefill-qwen3-30b-a3b-20261211/archive-ep4-exact-prefill'
reference = json.loads((BASE / 'hf_reference.json').read_text())
context = reference['prompt_ids'] + reference['generated_ids'][:13]
config = ParallelConfig(model=str(MODEL), world_size=4, attention_tp_size=1,
                  mode='load', archive=str(ARCHIVE), max_batch=4,
                  max_context=4096, block_size=16, num_blocks=1025,
                  prefill_chunk_size=128, dtype='bfloat16',
                  attention='flashinfer', timeout=1200,
                  overlap_weight_loading=True, ep_fused_moe=True)
engine = DistributedEngine(config, log_dir=OUT / 'workers')
try:
    replies = engine.teacher_logits(context, prefill_chunk_size=128)
    candidate = torch.tensor(replies[0]['logits'], dtype=torch.float32)
    rank_diff = max(abs(a-b) for reply in replies[1:]
                    for a,b in zip(replies[0]['logits'],reply['logits']))
finally:
    engine.close()

model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, local_files_only=True,
    trust_remote_code=False, low_cpu_mem_usage=False).to('cuda').eval()
with torch.inference_mode():
    hf = model(input_ids=torch.tensor([context], device='cuda'),
               use_cache=False).logits[0, -1].float().cpu()
baseline = torch.tensor(json.loads((BASE / 'teacher_logits.json').read_text())['128'],
                        dtype=torch.float32)


def compare(actual, expected):
    difference = actual - expected
    return {'max_abs': difference.abs().max().item(),
            'relative_rmse': (difference.square().mean().sqrt() /
                              expected.square().mean().sqrt()).item(),
            'top1_same': int(actual.argmax()) == int(expected.argmax())}


result = {'context_tokens': len(context), 'candidate_top1': int(candidate.argmax()),
          'hf_top1': int(hf.argmax()), 'baseline_top1': int(baseline.argmax()),
          'max_rank_abs_diff': rank_diff,
          'candidate_vs_hf_full': compare(candidate, hf),
          'baseline_vs_hf_full': compare(baseline, hf),
          'candidate_vs_baseline': compare(candidate, baseline)}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
