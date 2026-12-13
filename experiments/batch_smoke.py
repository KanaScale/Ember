"""Exercise grouped admissions, KV reuse, and every decode graph bucket."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ember.graphs.persistence import ensure_foundry_hook, prepare_foundry

BASE_PROMPT = "The capital of France is"
GROUPS = [
    [BASE_PROMPT] * 4,
    [BASE_PROMPT] * 2,
    ["Hello"],
    [BASE_PROMPT, "Mount Everest is located in"],
]
LONG_PROMPT = (
    "Continue this ordered list of colors with one more item: red, orange, yellow, "
    "green, blue, indigo, violet, black, white, gray, brown, pink, purple, "
    "gold, silver, cyan, magenta, teal, beige."
)
BOUNDARY_GROUPS = [[LONG_PROMPT] * 3, [LONG_PROMPT, "Hello"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), required=True)
    parser.add_argument("--archive")
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--graph-prefill", action="store_true")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument('--profile-output', type=Path,
                        help='write server-local per-step timings; diagnostic only')
    parser.add_argument('--group-repeats', type=int, default=1)
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", default="16GB")
    args = parser.parse_args()
    if args.group_repeats < 1 or (args.profile_output and args.profile_output.exists()):
        parser.error('positive repeats and a new profile output are required')
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    ensure_foundry_hook(args.mode, "experiments.batch_smoke")
    prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from ember.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive,
        max_batch=4, max_context=64 if args.boundary else 32,
        block_size=16, num_blocks=32 if args.boundary else 16,
        attention_backend=args.attention,
        graph_prefill=args.graph_prefill,
        full_prefill=args.full_prefill,
        prefill_chunk_size=args.prefill_chunk_size,
        chunk_attention_backend=args.chunk_attention,
        profile=args.profile_output is not None,
    )
    try:
        groups = (BOUNDARY_GROUPS if args.boundary else GROUPS) * args.group_repeats
        if args.boundary and len(engine.tokenizer.encode(LONG_PROMPT, add_special_tokens=True)) <= 16:
            raise AssertionError("boundary prompt does not cross a KV page")
        results = []
        for prompts in groups:
            futures = engine.submit_many(prompts, max_new_tokens=4)
            results.append([future.result(timeout=120)["token_ids"] for future in futures])
        stats = engine.execution_stats()
        free_blocks = engine.scheduler.blocks.free_count
        if args.profile_output:
            args.profile_output.parent.mkdir(parents=True, exist_ok=True)
            args.profile_output.write_text(json.dumps(engine.profile_report(), indent=2) + '\n')
    finally:
        engine.close()
    print(json.dumps({
        "mode": args.mode,
        "attention": args.attention,
        "graph_prefill": args.graph_prefill,
        "full_prefill": args.full_prefill,
        "prefill_chunk_size": args.prefill_chunk_size,
        "chunk_attention": args.chunk_attention,
        "groups": [{"prompts": prompts, "token_ids": tokens}
                   for prompts, tokens in zip(groups, results)],
        "stats": stats,
        "free_blocks": free_blocks,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
