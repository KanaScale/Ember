"""Inspect logits at the first Qwen3-30B-A3B EP/HF greedy divergence."""
import json
import os
from pathlib import Path
import sys

from runtime_real_ep_acceptance import ARCHIVE, MODEL, OUT, PYTHON, allocation, environment


if sys.argv[1:] != ['child']:
    allocation()
    os.execve(PYTHON, [PYTHON, __file__, 'child'], environment())

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


reference = json.loads((OUT / 'hf_reference.json').read_text())
context = reference['prompt_ids'] + reference['generated_ids'][:13]
config = ParallelConfig(model=str(MODEL), world_size=4, attention_tp_size=1,
                  mode='load', archive=str(ARCHIVE), max_batch=4,
                  max_context=4096, block_size=16, num_blocks=1025,
                  prefill_chunk_size=128, dtype='bfloat16',
                  attention='flashinfer', timeout=1200)
engine = DistributedEngine(config, log_dir=OUT / 'teacher-workers')
try:
    result = {'context': context, 'candidates': [6649, 38999]}
    full_logits = {}
    for chunk_size in (128, 0):
        replies = engine.teacher_logits(context, prefill_chunk_size=chunk_size)
        logits = [reply['logits'] for reply in replies]
        full_logits[str(chunk_size)] = logits[0]
        tops = sorted(range(len(logits[0])), key=logits[0].__getitem__, reverse=True)[:5]
        result[str(chunk_size)] = {
            'top_ids': tops,
            'top_scores': [logits[0][i] for i in tops],
            'candidate_scores': {str(i): logits[0][i] for i in result['candidates']},
            'max_rank_abs_diff': max(abs(a-b) for rank in logits[1:]
                                     for a,b in zip(logits[0], rank)),
        }
    (OUT / 'teacher_diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'teacher_logits.json').write_text(json.dumps(full_logits) + '\n')
    print(json.dumps(result), flush=True)
finally:
    engine.close()
