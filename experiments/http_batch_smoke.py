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
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    before = get_json(f"{args.url}/stats")
    barrier = threading.Barrier(args.count)

    def request_one(_: int) -> list[int]:
        barrier.wait(timeout=10)
        data = json.dumps({
            "prompt": "The capital of France is", "max_new_tokens": 8,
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
    prefix_matches_hf = all(tokens[:4] == [12095, 13, 576, 6722] for tokens in results)
    passed = batched and replayed and consistent and prefix_matches_hf
    print(json.dumps({
        "passed": passed, "batched": batched, "replayed": replayed,
        "consistent": consistent, "prefix_matches_hf": prefix_matches_hf,
        "results": results, "stats_before": before, "stats_after": after,
    }))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
