"""Exercise grouped admissions, KV reuse, and every decode graph bucket."""

from __future__ import annotations

import argparse
import json

from ember.persistence import ensure_foundry_hook, prepare_foundry

BASE_PROMPT = "The capital of France is"
GROUPS = [
    [BASE_PROMPT] * 4,
    [BASE_PROMPT] * 2,
    ["Hello"],
    [BASE_PROMPT, "Mount Everest is located in"],
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), required=True)
    parser.add_argument("--archive")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", default="16GB")
    args = parser.parse_args()
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    ensure_foundry_hook(args.mode, "experiments.batch_smoke")
    prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from ember.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive,
        max_batch=4, max_context=32, block_size=16, num_blocks=16,
    )
    try:
        results = []
        for prompts in GROUPS:
            futures = engine.submit_many(prompts, max_new_tokens=4)
            results.append([future.result(timeout=120)["token_ids"] for future in futures])
        stats = engine.execution_stats()
        free_blocks = engine.scheduler.blocks.free_count
    finally:
        engine.close()
    print(json.dumps({
        "mode": args.mode,
        "groups": [{"prompts": prompts, "token_ids": tokens}
                   for prompts, tokens in zip(GROUPS, results)],
        "stats": stats,
        "free_blocks": free_blocks,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
