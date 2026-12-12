"""Independent greedy-token check for the Qwen3-30B-A3B EP acceptance."""
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '4'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from runtime_real_ep_acceptance import MODEL, OUT, PROMPT


def main():
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
                                              trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, low_cpu_mem_usage=False).to('cuda').eval()
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=True)
    generated = []
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([prompt_ids], device='cuda'),
                       use_cache=True)
        for index in range(16):
            next_id = int(output.logits[:, -1].argmax(dim=-1).item())
            generated.append(next_id)
            if index < 15:
                output = model(input_ids=torch.tensor([[next_id]], device='cuda'),
                               past_key_values=output.past_key_values,
                               use_cache=True)
    ember = json.loads((OUT / 'load/summary.json').read_text())['first']['answer']['token_ids']
    result = {'reference': 'transformers', 'torch': torch.__version__,
              'transformers': __import__('transformers').__version__,
              'model': str(MODEL), 'prompt': PROMPT, 'prompt_ids': prompt_ids,
              'generated_ids': generated, 'ember_ids': ember,
              'same_prefix': generated[:len(ember)] == ember,
              'elapsed_seconds': time.perf_counter() - started}
    path = OUT / 'hf_reference.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
