"""Send concurrent HTTP requests and verify that serving actually batches them."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def get_json(url: str) -> dict:
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--expected-prefix", type=int, nargs="+", default=[12095, 13, 576, 6722])
    parser.add_argument("--min-chunk-steps", type=int, default=0)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    if args.max_new_tokens < len(args.expected_prefix):
        parser.error("--max-new-tokens must cover the expected prefix")
    if args.min_chunk_steps < 0:
        parser.error("--min-chunk-steps must be nonnegative")
    before = get_json(f"{args.url}/stats")
    barrier = threading.Barrier(args.count)

    def request_one(_: int) -> list[int]:
        barrier.wait(timeout=10)
        data = json.dumps({
            "prompt": args.prompt, "max_new_tokens": args.max_new_tokens,
        }).encode()
        request = Request(
            f"{args.url}/generate", data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=120) as response:
            return json.load(response)["token_ids"]

    with ThreadPoolExecutor(max_workers=args.count) as pool:
        results = list(pool.map(request_one, range(args.count)))
    after = get_json(f"{args.url}/stats")
    batched = any(
        int(size) >= 2 and count > before["planned_batch_sizes"].get(size, 0)
        for size, count in after["planned_batch_sizes"].items()
    )
    replayed = any(
        int(size) >= 2 and count > before["graph_replay_buckets"].get(size, 0)
        for size, count in after["graph_replay_buckets"].items()
    )
    consistent = all(tokens == results[0] for tokens in results)
    prefix_matches_hf = all(tokens[:len(args.expected_prefix)] == args.expected_prefix
                            for tokens in results)
    chunk_steps_delta = (after.get("chunk_prefill_steps", 0)
                         - before.get("chunk_prefill_steps", 0))
    chunk_prefill_used = chunk_steps_delta >= args.min_chunk_steps
    passed = batched and replayed and consistent and prefix_matches_hf and chunk_prefill_used
    print(json.dumps({
        "passed": passed, "batched": batched, "replayed": replayed,
        "consistent": consistent, "prefix_matches_hf": prefix_matches_hf,
        "chunk_steps_delta": chunk_steps_delta, "chunk_prefill_used": chunk_prefill_used,
        "results": results, "stats_before": before, "stats_after": after,
    }))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
