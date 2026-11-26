"""Greedy Hugging Face reference for the exact tokenizer prompt used by Ember."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False
    ).to("cuda").eval()
    inputs = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=True).to("cuda")
    with torch.inference_mode():
        generated = model.generate(
            **inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    tokens = generated[0, inputs.input_ids.shape[1]:].tolist()
    print(json.dumps({"token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
