"""Measure per-token timings for matching prompts with vLLM AsyncLLM."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import time
from pathlib import Path

from experiments.batch_smoke import BASE_PROMPT, LONG_PROMPT


async def measure(engine, params, label: str, stagger_ms: float) -> tuple[list[dict], float]:
    async def one(name: str, prompt: str) -> dict:
        started = time.perf_counter()
        sample_times: list[float] = []
        token_ids: list[int] = []
        async for output in engine.generate(prompt, params, f"{label}-{name}"):
            if not output.outputs:
                continue
            current = list(output.outputs[0].token_ids)
            if len(current) > len(token_ids):
                sample_times.extend([time.perf_counter()] * (len(current) - len(token_ids)))
                token_ids = current
        finished = time.perf_counter()
        return {
            "name": name, "token_ids": token_ids,
            "_started_at": started,
            "ttft_seconds": sample_times[0] - started if sample_times else None,
            "token_intervals_seconds": [b - a for a, b in zip(sample_times, sample_times[1:])],
            "total_seconds": finished - started,
        }

    long_task = asyncio.create_task(one("long", LONG_PROMPT))
    if stagger_ms:
        await asyncio.sleep(stagger_ms / 1000)
    short_task = asyncio.create_task(one("short", BASE_PROMPT))
    requests = await asyncio.gather(long_task, short_task)
    actual_stagger_ms = (requests[1].pop("_started_at")
                         - requests[0].pop("_started_at")) * 1000
    return requests, actual_stagger_ms


async def warm_and_measure(engine, params, stagger_ms: float) -> tuple[list[dict], float, float]:
    try:
        await measure(engine, params, "warmup", stagger_ms)
        started = time.perf_counter()
        requests, actual_stagger_ms = await measure(engine, params, "measured", stagger_ms)
        return requests, time.perf_counter() - started, actual_stagger_ms
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stagger-ms", type=float, default=0.0)
    args = parser.parse_args()
    if args.stagger_ms < 0:
        parser.error("--stagger-ms must be nonnegative")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error("--output must not already exist")

    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    engine_args = AsyncEngineArgs(
        model=args.model, dtype="bfloat16", tensor_parallel_size=1,
        max_model_len=64, max_num_seqs=4, max_num_batched_tokens=64,
        gpu_memory_utilization=0.15, enforce_eager=True,
        enable_prefix_caching=False, trust_remote_code=False,
    )
    started = time.perf_counter()
    engine = AsyncLLM.from_engine_args(engine_args)
    ready_seconds = time.perf_counter() - started
    params = SamplingParams(temperature=0, max_tokens=8)
    requests, measured_seconds, actual_stagger_ms = asyncio.run(
        warm_and_measure(engine, params, args.stagger_ms)
    )

    passed = (
        len(requests) == 2
        and requests[0]["token_ids"][:4] == [3555, 374, 279, 1790]
        and requests[1]["token_ids"][:4] == [12095, 13, 576, 6722]
    )
    summary = {
        "passed": passed, "model": str(Path(args.model).resolve()),
        "vllm_version": importlib.metadata.version("vllm"),
        "vllm_module": str(Path(vllm.__file__).resolve()),
        "requested_stagger_ms": args.stagger_ms,
        "actual_stagger_ms": actual_stagger_ms,
        "configuration": {"max_model_len": 64, "max_num_seqs": 4,
                          "max_num_batched_tokens": 64, "gpu_memory_utilization": 0.15,
                          "enforce_eager": True, "enable_prefix_caching": False},
        "ready_seconds": ready_seconds,
        "measured_seconds": measured_seconds,
        "requests": requests,
    }
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"passed": passed, "output": str(output)}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
