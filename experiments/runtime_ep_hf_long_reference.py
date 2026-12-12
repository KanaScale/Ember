"""HF BF16 greedy reference for the existing four 128-token EP requests."""
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '4'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from runtime_real_ep_acceptance import FOUR_PROMPTS, MODEL, allocation


ROOT = Path('/home/kanascale/Ember/experiments/runs/ep-long-output-20261211')


def main():
    lease, observed = allocation()
    began = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=False).to('cuda').eval()
    outputs = [json.loads((ROOT / f'{name}/summary.json').read_text())['outputs']
               for name in ('baseline', 'fused')]
    rows = []
    with torch.inference_mode():
        for index, prompt in enumerate(FOUR_PROMPTS):
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            state = model(input_ids=torch.tensor([prompt_ids], device='cuda'), use_cache=True)
            ids = []
            for step in range(128):
                token = int(state.logits[:, -1].argmax(dim=-1).item())
                ids.append(token)
                if step < 127:
                    state = model(input_ids=torch.tensor([[token]], device='cuda'),
                                  past_key_values=state.past_key_values, use_cache=True)
            prefixes = [next((j for j, (a, b) in enumerate(zip(ids, output[index])) if a != b),
                             min(len(ids), len(output[index]))) for output in outputs]
            rows.append(dict(prompt=prompt, prompt_ids=prompt_ids, reference_ids=ids,
                             baseline_prefix=prefixes[0], fused_prefix=prefixes[1]))
            print(index, prefixes, flush=True)
    result = dict(lease=lease, allocated_at=observed, seconds=time.perf_counter()-began,
                  torch=torch.__version__, transformers=__import__('transformers').__version__,
                  rows=rows)
    (ROOT / 'hf_128_reference.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
