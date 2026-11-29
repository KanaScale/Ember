"""Collect same-host concurrent greedy outputs and top logprobs for diagnosis."""

from __future__ import annotations

import argparse
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from sglang_samehost_throughput import PROMPT


def generate(url: str, barrier: threading.Barrier, max_tokens: int) -> dict:
    body = json.dumps({
        "text": PROMPT,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_tokens,
                            "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": -1,
        "top_logprobs_num": 5,
        "stream": False,
    }).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    barrier.wait(timeout=20)
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    ids = result["output_ids"]
    if len(ids) != max_tokens:
        raise ValueError(f"expected {max_tokens} tokens, got {len(ids)}")
    meta = result["meta_info"]
    top = meta.get("output_top_logprobs")
    chosen = meta.get("output_token_logprobs")
    if not isinstance(top, list) or len(top) != max_tokens:
        raise ValueError("missing output top logprobs")
    return {"token_ids": ids, "output_top_logprobs": top,
            "output_token_logprobs": chosen}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31883")
    parser.add_argument("--expected-hostname", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if socket.gethostname() != args.expected_hostname:
        parser.error("client is not on the expected server host")
    if urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("service URL must be loopback")
    if min(args.runs, args.concurrency, args.max_new_tokens) < 1:
        parser.error("runs, concurrency and max-new-tokens must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"client_hostname": socket.gethostname(), "url": args.url,
               "prompt": PROMPT, "concurrency": args.concurrency,
               "max_new_tokens": args.max_new_tokens, "runs": []}
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for index in range(args.runs):
            barrier = threading.Barrier(args.concurrency + 1)
            futures = [pool.submit(generate, args.url.rstrip("/"), barrier,
                                   args.max_new_tokens) for _ in range(args.concurrency)]
            barrier.wait(timeout=20)
            summary["runs"].append({"index": index,
                                    "requests": [future.result() for future in futures]})
            (args.output / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "runs": args.runs}))


if __name__ == "__main__":
    main()
