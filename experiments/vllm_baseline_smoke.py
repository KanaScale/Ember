"""Check matching Qwen3 prompts on an existing vLLM installation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

from experiments.batch_smoke import BASE_PROMPT, LONG_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error("--output must not already exist")

    import vllm
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    llm = LLM(
        model=args.model, dtype="bfloat16", tensor_parallel_size=1,
        max_model_len=64, max_num_seqs=4, max_num_batched_tokens=64,
        gpu_memory_utilization=0.15, enforce_eager=True,
        enable_prefix_caching=False, trust_remote_code=False,
    )
    ready_seconds = time.perf_counter() - started
    prompts = [LONG_PROMPT, BASE_PROMPT]
    params = SamplingParams(temperature=0, max_tokens=8)
    warmup_started = time.perf_counter()
    llm.generate(prompts, params, use_tqdm=False)
    warmup_seconds = time.perf_counter() - warmup_started
    measured_started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    measured_seconds = time.perf_counter() - measured_started

    requests = []
    for prompt, request in zip(prompts, outputs):
        metrics = request.metrics
        arrival = getattr(metrics, "arrival_time", None)
        first = getattr(metrics, "first_token_time", None)
        finished = getattr(metrics, "finished_time", None)
        requests.append({
            "prompt": prompt,
            "token_ids": request.outputs[0].token_ids,
            "ttft_seconds": first - arrival if first is not None and arrival is not None else None,
            "total_seconds": finished - arrival if finished is not None and arrival is not None else None,
        })
    passed = (
        len(requests) == 2
        and requests[0]["token_ids"][:4] == [3555, 374, 279, 1790]
        and requests[1]["token_ids"][:4] == [12095, 13, 576, 6722]
    )
    summary = {
        "passed": passed, "model": str(Path(args.model).resolve()),
        "vllm_version": importlib.metadata.version("vllm"),
        "vllm_module": str(Path(vllm.__file__).resolve()),
        "configuration": {"max_model_len": 64, "max_num_seqs": 4,
                          "max_num_batched_tokens": 64, "gpu_memory_utilization": 0.15,
                          "enforce_eager": True, "enable_prefix_caching": False},
        "ready_seconds": ready_seconds, "warmup_seconds": warmup_seconds,
        "measured_seconds": measured_seconds, "requests": requests,
    }
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"passed": passed, "output": str(output)}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
