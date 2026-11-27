"""Measure one warm and one repeated batch without changing the serving API."""

from __future__ import annotations

import argparse
import json
import statistics
import time

from ember.persistence import ensure_foundry_hook, prepare_foundry
from experiments.batch_smoke import LONG_PROMPT

PROMPT = "The capital of France is"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), required=True)
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="flashinfer")
    parser.add_argument("--archive")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--workload", choices=("short", "long"), default="short")
    parser.add_argument("--graph-prefill", action="store_true")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", default="16GB")
    args = parser.parse_args()
    if args.tokens < 2 or (args.workload == "long" and args.tokens > 14):
        parser.error("tokens must be >=2 and <=14 for the long workload")
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    ensure_foundry_hook(args.mode, "experiments.profile_decode")
    foundry_prepare_seconds = prepare_foundry(
        args.mode, args.archive, args.base_addr, args.region_size,
    )
    from ember.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, attention_backend=args.attention,
        max_batch=4, max_context=64, block_size=16, num_blocks=32, profile=True,
        graph_prefill=args.graph_prefill,
        full_prefill=args.full_prefill,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    try:
        prompt = LONG_PROMPT if args.workload == "long" else PROMPT
        batches = []
        for label in ("warmup", "measured"):
            started = time.perf_counter()
            futures = engine.submit_many([prompt] * 4, max_new_tokens=args.tokens)
            outputs = [future.result(timeout=120)["token_ids"] for future in futures]
            batches.append({"label": label, "elapsed_seconds": time.perf_counter() - started,
                            "token_ids": outputs})
        report = engine.profile_report()
        report["foundry_prepare_seconds"] = foundry_prepare_seconds
    finally:
        engine.close()

    measured = report["requests"][4:]
    intervals = [value for request in measured for value in request["token_intervals_seconds"]]
    report["measured_summary"] = {
        "mean_ttft_seconds": statistics.mean(request["ttft_seconds"] for request in measured),
        "mean_tpot_seconds": statistics.mean(intervals),
        "generated_tokens_per_second": sum(request["generated_tokens"] for request in measured)
        / batches[1]["elapsed_seconds"],
    }
    print(json.dumps({"mode": args.mode, "attention": args.attention,
                      "graph_prefill": args.graph_prefill,
                      "full_prefill": args.full_prefill,
                      "prefill_chunk_size": args.prefill_chunk_size,
                      "workload": args.workload,
                      "batches": batches, "profile": report}))


if __name__ == "__main__":
    main()
