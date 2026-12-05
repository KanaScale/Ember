"""Independent Transformers greedy reference on one allocated GPU."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                local_files_only=True, attn_implementation="eager").cuda().eval()
    cases = [["The capital of France is"], ["One plus one is", "The capital of France is"],
             ["The capital of France is", "One plus one is", "Hello", "Write a short poem"],
             ["Hello", "One plus one is", "The capital of France is"], ["The capital of France is"],
             ["Read the following numbers carefully: one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen. The next number is"]]
    cache = {}
    with torch.inference_mode():
        for prompt in {p for case in cases for p in case}:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                       pad_token_id=tokenizer.eos_token_id)
            cache[prompt] = generated[0, inputs.input_ids.shape[1]:].tolist()
    args.output.write_text(json.dumps({"outputs": [[cache[p] for p in case] for case in cases]}, indent=2))
    teachers = []
    with torch.inference_mode():
        for prompt in cases[2]:
            prefix = tokenizer.encode(prompt, add_special_tokens=True)
            for extra in (0, 1, 3, 6):
                tokens = prefix + cache[prompt][:extra]
                past = None
                for token in tokens:
                    output = model(torch.tensor([[token]], device="cuda"), past_key_values=past, use_cache=True)
                    past = output.past_key_values
                logits = output.logits[0, -1]
                teachers.append({"tokens": tokens, "logits": logits.float().cpu()})
    torch.save(teachers, args.output.with_suffix(".pt"))


if __name__ == "__main__":
    main()
