"""Compare full BF16 logits at the EP/Transformers token divergence."""
import json
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '4'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoModelForCausalLM

from runtime_real_ep_acceptance import MODEL, OUT


reference = json.loads((OUT / 'hf_reference.json').read_text())
ember = json.loads((OUT / 'teacher_logits.json').read_text())
context = reference['prompt_ids'] + reference['generated_ids'][:13]
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, local_files_only=True,
    trust_remote_code=False, low_cpu_mem_usage=False).to('cuda').eval()

with torch.inference_mode():
    full = model(input_ids=torch.tensor([context], device='cuda'),
                 use_cache=False).logits[0, -1].float().cpu()
    output = model(input_ids=torch.tensor([reference['prompt_ids']], device='cuda'),
                   use_cache=True)
    for token in reference['generated_ids'][:13]:
        output = model(input_ids=torch.tensor([[token]], device='cuda'),
                       past_key_values=output.past_key_values, use_cache=True)
    decode = output.logits[0, -1].float().cpu()


def describe(logits):
    values, ids = torch.topk(logits, 5)
    return {'top_ids': ids.tolist(), 'top_scores': values.tolist(),
            'candidate_scores': {str(i): float(logits[i]) for i in (6649, 38999)}}


def compare(actual, expected):
    difference = actual - expected
    return {'max_abs': float(difference.abs().max()),
            'relative_rmse': float(difference.square().mean().sqrt() /
                                   expected.square().mean().sqrt()),
            'top1_same': int(actual.argmax()) == int(expected.argmax())}


result = {'context': context, 'hf_full': describe(full), 'hf_decode': describe(decode),
          'hf_full_vs_decode': compare(full, decode), 'ember': {}}
for path in ('128', '0'):
    logits = torch.tensor(ember[path], dtype=torch.float32)
    result['ember'][path] = {'logits': describe(logits),
                             'vs_hf_full': compare(logits, full),
                             'vs_hf_decode': compare(logits, decode)}
(OUT / 'hf_divergence.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
