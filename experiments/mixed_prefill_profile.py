"""Measure short-request progress alongside a long prefill request."""

from __future__ import annotations

import argparse
import json

from ember.persistence import ensure_foundry_hook, prepare_foundry
from experiments.batch_smoke import BASE_PROMPT, LONG_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), default="eager")
    parser.add_argument("--archive")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--full-prefill", action="store_true")
    args = parser.parse_args()
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if args.full_prefill == (args.prefill_chunk_size is not None):
        parser.error("choose exactly one of --full-prefill and --prefill-chunk-size")

    ensure_foundry_hook(args.mode, "experiments.mixed_prefill_profile")
    prepare_foundry(args.mode, args.archive, 0x400000000000, "16GB")
    from ember.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, attention_backend="flashinfer",
        max_batch=4, max_context=64, block_size=16, num_blocks=32, profile=True,
        full_prefill=args.full_prefill, prefill_chunk_size=args.prefill_chunk_size,
    )
    try:
        warmup = engine.submit_many([LONG_PROMPT, BASE_PROMPT], max_new_tokens=8)
        for future in warmup:
            future.result(timeout=120)
        before = engine.execution_stats()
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
    passed = (
        outputs[0]["token_ids"][:4] == [3555, 374, 279, 1790]
        and outputs[1]["token_ids"][:4] == [12095, 13, 576, 6722]
        and free_blocks == 31
        and (args.prefill_chunk_size is None or mixed_steps_delta > 0)
    )
    print(json.dumps({
        "passed": passed, "mode": args.mode,
        "full_prefill": args.full_prefill,
        "prefill_chunk_size": args.prefill_chunk_size,
        "requests": requests, "execution": stats,
        "mixed_chunk_decode_steps_delta": mixed_steps_delta,
        "free_blocks": free_blocks,
    }))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
