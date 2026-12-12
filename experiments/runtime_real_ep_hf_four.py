"""Check four EP request outputs against unsharded Transformers greedy decode."""
import json
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '4'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from runtime_real_ep_acceptance import FOUR_PROMPTS, MODEL, OUT


tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, local_files_only=True,
    low_cpu_mem_usage=False).to('cuda').eval()
ember = json.loads((OUT / 'load/summary.json').read_text())['four']
rows = []
with torch.inference_mode():
    for prompt, answer in zip(FOUR_PROMPTS, ember):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        output = model(input_ids=torch.tensor([prompt_ids], device='cuda'),
                       use_cache=True)
        ids = []
        for position in range(16):
            token = int(output.logits[:, -1].argmax(dim=-1).item())
            ids.append(token)
            if position < 15:
                output = model(input_ids=torch.tensor([[token]], device='cuda'),
                               past_key_values=output.past_key_values,
                               use_cache=True)
        actual = answer['answer']['token_ids']
        prefix = next((i for i, (a, b) in enumerate(zip(ids, actual)) if a != b),
                      min(len(ids), len(actual)))
        rows.append({'prompt': prompt, 'reference_ids': ids, 'ember_ids': actual,
                     'common_prefix_tokens': prefix})
(OUT / 'hf_four_reference.json').write_text(json.dumps(rows, indent=2) + '\n')
print(json.dumps([{'prompt': x['prompt'], 'common_prefix_tokens':
                   x['common_prefix_tokens']} for x in rows]), flush=True)
