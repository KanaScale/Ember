"""Inspect logits for the first-token C16 batch-shape divergence."""
from pathlib import Path
import json
import os
import subprocess
import sys

import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-c16-first-token-20261212'
ARCHIVE = ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16'
CLAIM = 'c_5b92712512944cc2a0aad41d0dad8c4d'


def child():
    import torch
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine

    config = ParallelConfig(model=str(benchmark.measure.MODEL), world_size=4,
        attention_tp_size=1, mode='load', archive=str(ARCHIVE), max_batch=16,
        max_context=4096, block_size=16, num_blocks=1025,
        prefill_chunk_size=128, dtype='bfloat16', attention='flashinfer',
        timeout=1200, overlap_weight_loading=True, ep_fused_moe=True,
        ep_attention_dp=True, ep_decode_relay=True, admission_window_ms=5)
    engine = DistributedEngine(config, log_dir=OUT / 'workers')
    try:
        prompt = benchmark.measure.PROMPTS[9 % 4] + ' Case 16-9.'
        tokens = engine.tokenizer.encode(prompt, add_special_tokens=True)
        replies = engine.teacher_logits(tokens, prefill_chunk_size=128)
        logits = torch.tensor(replies[0]['logits']).float()
        values, ids = torch.topk(logits, 8)
        result = {'prompt': prompt, 'input_tokens': tokens,
                  'top_ids': ids.tolist(), 'top_logits': values.tolist(),
                  'old_token_576_logit': logits[576].item(),
                  'new_token_16_logit': logits[16].item(),
                  'capture_calls': [x['capture_calls'] for x in engine.rank_startup]}
        OUT.joinpath('logits.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        engine.close()


def main():
    assert not OUT.exists()
    benchmark.measure.LEASE = CLAIM
    try:
        status = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '0', '1', '2', '3']))
        assert any(x['id'] == CLAIM and x['state'] == 'active' and
                   x['active_gpu_ids'] == ['0', '1', '2', '3']
                   for x in status['my_allocations'])
        OUT.mkdir()
        env = benchmark.environment('ember')
        subprocess.run([benchmark.measure.PYTHON, __file__, 'child'],
                       cwd=ROOT, env=env, check=True)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    child() if sys.argv[1:] == ['child'] else main()
