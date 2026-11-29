"""Measure a fixed SGLang TP workload on the server host, preserving raw output."""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


PROMPT = "Continue this ordered list of colors: red, orange, yellow, green, blue, indigo, violet. Next colors:"


def generate(url: str, max_tokens: int, barrier: threading.Barrier | None = None) -> dict:
    body = json.dumps({
        "text": PROMPT,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_tokens,
            "ignore_eos": True,
        },
        "stream": True,
    }).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    if barrier is not None:
        barrier.wait(timeout=20)
    started = time.perf_counter()
    token_ids: list[int] = []
    arrival: list[float] = []
    event_lines: list[str] = []
    server_e2e: float | None = None
    request_id: str | None = None
    done = False
    with urlopen(request, timeout=180) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected text/event-stream")
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line:
                event_lines.append(line)
                continue
            data = "\n".join(part[5:].strip() for part in event_lines
                             if part.startswith("data:"))
            event_lines.clear()
            if data == "[DONE]":
                done = True
                break
            if not data:
                continue
            payload = json.loads(data)
            if "error" in payload:
                raise RuntimeError(payload["error"])
            current = payload["output_ids"]
            if (not isinstance(current, list) or len(current) < len(token_ids)
                    or current[:len(token_ids)] != token_ids):
                raise ValueError("noncumulative output_ids")
            arrival.extend([time.perf_counter()] * (len(current) - len(token_ids)))
            token_ids = current
            meta = payload.get("meta_info", {})
            request_id = meta.get("id", request_id)
            value = meta.get("e2e_latency")
            if isinstance(value, (int, float)):
                server_e2e = float(value)
    ended = time.perf_counter()
    if not done or len(token_ids) != max_tokens:
        raise ValueError(f"incomplete SSE output: done={done}, tokens={len(token_ids)}")
    return {
        "token_ids": token_ids,
        "request_id": request_id,
        "ttft_seconds": arrival[0] - started,
        "token_intervals_seconds": [b - a for a, b in zip(arrival, arrival[1:])],
        "total_seconds": ended - started,
        "server_e2e_seconds": server_e2e,
        "_started": started,
        "_ended": ended,
    }


def batch(pool: ThreadPoolExecutor, url: str, count: int, max_tokens: int,
          expected: list[int] | None) -> dict:
    barrier = threading.Barrier(count + 1)
    futures = [pool.submit(generate, url, max_tokens, barrier) for _ in range(count)]
    barrier.wait(timeout=20)
    results = [future.result() for future in futures]
    reference = expected if expected is not None else results[0]["token_ids"]
    matches_reference = all(item["token_ids"] == reference for item in results)
    makespan = max(item["_ended"] for item in results) - min(item["_started"] for item in results)
    for item in results:
        del item["_started"], item["_ended"]
    return {
        "concurrency": count,
        "makespan_seconds": makespan,
        "output_tokens_per_second": count * max_tokens / makespan,
        "requests": results,
        "token_reference": reference,
        "token_sequences_match": matches_reference,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31883")
    parser.add_argument("--expected-hostname", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="summary.json from the other AllReduce mode")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    hostname = socket.gethostname()
    if hostname != args.expected_hostname:
        parser.error(f"timing host mismatch: got {hostname}")
    if urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("same-host timing requires a loopback service URL")
    if args.runs < 1 or args.max_new_tokens < 1 or any(n < 1 for n in args.concurrency):
        parser.error("runs, max-new-tokens, and concurrency must be positive")
    expected = None
    if args.reference:
        previous = json.loads(args.reference.read_text(encoding="utf-8"))
        expected = previous["token_reference_by_concurrency"]
        if (previous["prompt"] != PROMPT or previous["max_new_tokens"] != args.max_new_tokens
                or sorted(previous["concurrency"]) != sorted(args.concurrency)):
            parser.error("reference workload differs")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {
        "url": args.url, "client_hostname": hostname,
        "measurement": "same-host HTTP SSE event arrival", "prompt": PROMPT,
        "max_new_tokens": args.max_new_tokens, "concurrency": args.concurrency,
        "runs_requested": args.runs, "reference": str(args.reference) if args.reference else None,
        "runs": [], "token_reference_by_concurrency": expected or {},
    }
    with ThreadPoolExecutor(max_workers=max(args.concurrency)) as pool:
        generate(args.url.rstrip("/"), args.max_new_tokens)
        for count in args.concurrency:
            for index in range(args.runs):
                key = str(count)
                result = batch(pool, args.url.rstrip("/"), count, args.max_new_tokens,
                               summary["token_reference_by_concurrency"].get(key))
                summary["token_reference_by_concurrency"].setdefault(
                    key, result.pop("token_reference"))
                summary["runs"].append({"index": index, **result})
                (args.output / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["medians_by_concurrency"] = {}
    for count in args.concurrency:
        runs = [run for run in summary["runs"] if run["concurrency"] == count]
        requests = [request for run in runs for request in run["requests"]]
        server_e2e = [item["server_e2e_seconds"] for item in requests
                      if item["server_e2e_seconds"] is not None]
        summary["medians_by_concurrency"][str(count)] = {
            "output_tokens_per_second": statistics.median(
                run["output_tokens_per_second"] for run in runs),
            "ttft_seconds": statistics.median(item["ttft_seconds"] for item in requests),
            "total_seconds": statistics.median(item["total_seconds"] for item in requests),
            "server_e2e_seconds": statistics.median(server_e2e) if server_e2e else None,
        }
    # Completion and exact greedy agreement are separate outcomes: TP kernels
    # can expose numerical tie differences at a fixed output length.
    summary["all_passed"] = True
    summary["all_outputs_match_reference"] = all(
        run["token_sequences_match"] for run in summary["runs"])
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": True,
                      "all_outputs_match_reference": summary["all_outputs_match_reference"],
                      "medians_by_concurrency": summary["medians_by_concurrency"]}))


if __name__ == "__main__":
    main()
