"""Independent full-prompt Transformers FP32 reference, layer-placed on four GPUs."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.compare_native_engines import PROMPTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
        local_files_only=True, attn_implementation='eager').eval()
    model.model.embed_tokens.to('cuda:0')
    model.model.rotary_emb.to('cuda:0')
    def move(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(x, device) for x in value)
        if isinstance(value, dict):
            return {k: move(v, device) for k, v in value.items()}
        return value
    for index, layer in enumerate(model.model.layers):
        device = f'cuda:{index * 4 // len(model.model.layers)}'
        layer.to(device)
        def hook(module, positional, kwargs, device=device):
            return move(positional, device), move(kwargs, device)
        layer.register_forward_pre_hook(hook, with_kwargs=True)
    model.model.norm.to('cuda:3')
    model.lm_head.to('cuda:3')
    tokens = tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
    assert len(tokens) == 25
    with torch.inference_mode():
        output = model(torch.tensor([tokens], device='cuda:0'), use_cache=False)
        logits = output.logits[0, -1].float().cpu()
    torch.save({'tokens': tokens, 'logits': logits, 'dtype': 'float32',
                'implementation': type(model).__name__, 'attention': 'eager'}, args.output / 'reference.pt')
    (args.output / 'reference.json').write_text(json.dumps({'tokens': tokens, 'logits': logits.tolist()}))
    print('Independent FP32 reference completed', flush=True)


if __name__ == '__main__':
    main()
