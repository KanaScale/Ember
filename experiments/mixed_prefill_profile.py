"""Measure short-request progress alongside a long prefill request."""

from __future__ import annotations

import argparse
import json
import time

from ember.persistence import ensure_foundry_hook, prepare_foundry
from experiments.batch_smoke import BASE_PROMPT, LONG_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), default="eager")
    parser.add_argument("--archive")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--stagger-ms", type=float, default=0.0,
                        help="submit the short request this many milliseconds after the long request")
    parser.add_argument("--sync-profile", action="store_true",
                        help="synchronize around measured forwards to locate execution cost")
    args = parser.parse_args()
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if args.full_prefill == (args.prefill_chunk_size is not None):
        parser.error("choose exactly one of --full-prefill and --prefill-chunk-size")
    if args.stagger_ms < 0:
        parser.error("--stagger-ms must be nonnegative")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")

    ensure_foundry_hook(args.mode, "experiments.mixed_prefill_profile")
    prepare_foundry(args.mode, args.archive, 0x400000000000, "16GB")
    from ember.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, attention_backend="flashinfer",
        max_batch=4, max_context=64, block_size=16, num_blocks=32, profile=True,
        full_prefill=args.full_prefill, prefill_chunk_size=args.prefill_chunk_size,
        chunk_attention_backend=args.chunk_attention,
    )
    try:
        warmup = engine.submit_many([LONG_PROMPT, BASE_PROMPT], max_new_tokens=8)
        for future in warmup:
            future.result(timeout=120)
        before = engine.execution_stats()
        timed_calls = []
        if args.sync_profile:
            import torch

            def timed(kind, original):
                def call(*call_args, **call_kwargs):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    result = original(*call_args, **call_kwargs)
                    torch.cuda.synchronize()
                    item = {"kind": kind, "seconds": time.perf_counter() - started}
                    if kind == "chunk":
                        item.update(tokens=call_args[0].numel(), past_tokens=call_args[2].numel(),
                                    sample=call_kwargs["sample"])
                    elif kind == "full":
                        item["tokens"] = call_args[0].numel()
                    else:
                        item["batch_size"] = len(call_args[0].tasks)
                    timed_calls.append(item)
                    return result
                return call

            engine.model.prefill = timed("full", engine.model.prefill)
            engine.model.prefill_chunk = timed("chunk", engine.model.prefill_chunk)
            engine.graphs.execute = timed("decode", engine.graphs.execute)
        if args.stagger_ms:
            submitted_at = time.perf_counter()
            long_future = engine.submit(LONG_PROMPT, max_new_tokens=8)
            time.sleep(args.stagger_ms / 1000)
            short_future = engine.submit(BASE_PROMPT, max_new_tokens=8)
            actual_stagger_ms = (time.perf_counter() - submitted_at) * 1000
            futures = [long_future, short_future]
        else:
            actual_stagger_ms = 0.0
            futures = engine.submit_many([LONG_PROMPT, BASE_PROMPT], max_new_tokens=8)
        outputs = [future.result(timeout=120) for future in futures]
        profile = engine.profile_report()
        free_blocks = engine.scheduler.blocks.free_count
    finally:
        engine.close()

    by_id = {request["request_id"]: request for request in profile["requests"]}
    requests = {name: by_id[output["request_id"]]
                for name, output in zip(("long", "short"), outputs)}
    stats = profile["execution"]
    mixed_steps_delta = (stats["mixed_chunk_decode_steps"]
                         - before["mixed_chunk_decode_steps"])
    chunk_plan_calls_delta = (stats["chunk_attention_plan_calls"]
                              - before["chunk_attention_plan_calls"])
    chunk_plan_seconds_delta = (stats["chunk_attention_plan_seconds"]
                                - before["chunk_attention_plan_seconds"])
    chunk_plan_stages_delta = {
        stage: stats[f"chunk_attention_{stage}_seconds"]
               - before[f"chunk_attention_{stage}_seconds"]
        for stage in ("metadata", "tensor", "wrapper_plan")
    }
    correctness_passed = (
        outputs[0]["token_ids"][:4] == [3555, 374, 279, 1790]
        and outputs[1]["token_ids"][:4] == [12095, 13, 576, 6722]
        and free_blocks == 31
    )
    overlap_observed = mixed_steps_delta > 0 if args.prefill_chunk_size else None
    passed = correctness_passed and (
        args.stagger_ms > 0 or overlap_observed is not False
    )
    print(json.dumps({
        "passed": passed, "mode": args.mode,
        "correctness_passed": correctness_passed,
        "overlap_observed": overlap_observed,
        "full_prefill": args.full_prefill,
        "prefill_chunk_size": args.prefill_chunk_size,
        "chunk_attention": args.chunk_attention,
        "requested_stagger_ms": args.stagger_ms,
        "actual_stagger_ms": actual_stagger_ms,
        "sync_profile": args.sync_profile,
        "timed_calls": timed_calls,
        "token_ids": {name: output["token_ids"]
                      for name, output in zip(("long", "short"), outputs)},
        "requests": requests, "execution": stats,
        "mixed_chunk_decode_steps_delta": mixed_steps_delta,
        "chunk_attention_plan_calls_delta": chunk_plan_calls_delta,
        "chunk_attention_plan_seconds_delta": chunk_plan_seconds_delta,
        "chunk_attention_plan_stages_seconds_delta": chunk_plan_stages_delta,
        "free_blocks": free_blocks,
    }))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
