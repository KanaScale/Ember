"""Measure Ember SSE on the server host without an SSH port forward."""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


SHORT_PROMPT = "The capital of France is"
LONG_PROMPT = (
    "Continue this ordered list of colors with one more item: red, orange, yellow, "
    "green, blue, indigo, violet, black, white, gray, brown, pink, purple, "
    "gold, silver, cyan, magenta, teal, beige."
)
EXPECTED = {
    "long": [3555, 374, 279, 1790, 1894, 304, 279, 8500],
    "short": [12095, 13, 576, 6722, 315, 279, 3639, 4180],
}


def request(url: str, name: str, prompt: str, started: dict | None = None,
            ready: threading.Event | None = None) -> dict:
    began = time.perf_counter()
    if started is not None:
        started["at"] = began
    if ready is not None:
        ready.set()
    body = json.dumps({"prompt": prompt, "max_new_tokens": 8}).encode()
    req = Request(url + "/generate_stream", data=body,
                  headers={"Content-Type": "application/json"}, method="POST")
    token_ids: list[int] = []
    sample_times: list[float] = []
    event_lines: list[str] = []
    done = False
    with urlopen(req, timeout=120) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError(f"{name}: expected text/event-stream")
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line:
                event_lines.append(line)
                continue
            data = "\n".join(part[5:].strip() for part in event_lines
                             if part.startswith("data:"))
            event_lines.clear()
            if not data:
                continue
            if data == "[DONE]":
                done = True
                break
            payload = json.loads(data)
            if "error" in payload:
                raise RuntimeError(f"{name}: {payload['error']}")
            current = payload["output_ids"]
            if (not isinstance(current, list) or len(current) < len(token_ids)
                    or current[:len(token_ids)] != token_ids):
                raise ValueError(f"{name}: invalid cumulative output_ids")
            sample_times.extend([time.perf_counter()] * (len(current) - len(token_ids)))
            token_ids = current
    ended = time.perf_counter()
    if not done:
        raise ValueError(f"{name}: stream ended without [DONE]")
    return {
        "name": name,
        "token_ids": token_ids,
        "prompt": prompt,
        "ttft_seconds": sample_times[0] - began if sample_times else None,
        "token_intervals_seconds": [b - a for a, b in zip(sample_times, sample_times[1:])],
        "total_seconds": ended - began,
    }


def pair(pool: ThreadPoolExecutor, url: str, stagger_ms: float) -> dict:
    started: dict = {}
    ready = threading.Event()
    long = pool.submit(request, url, "long", LONG_PROMPT, started, ready)
    if not ready.wait(timeout=5):
        raise TimeoutError("long request did not start")
    remaining = started["at"] + stagger_ms / 1000 - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)
    short_started: dict = {}
    short_ready = threading.Event()
    short = pool.submit(request, url, "short", SHORT_PROMPT, short_started, short_ready)
    if not short_ready.wait(timeout=5):
        raise TimeoutError("short request did not start")
    requests = [long.result(), short.result()]
    if any(item["token_ids"] != EXPECTED[item["name"]] for item in requests):
        raise ValueError("complete output tokens differ from reference")
    return {"actual_stagger_ms": (short_started["at"] - started["at"]) * 1000,
            "requests": requests, "passed": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31885")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--stagger-ms", type=float, default=10)
    args = parser.parse_args()
    if args.runs < 1 or args.stagger_ms < 0:
        parser.error("--runs must be positive and --stagger-ms nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"url": args.url, "api": "ember", "runs_requested": args.runs,
               "stagger_ms": args.stagger_ms,
               "measurement": "same-host HTTP SSE event arrival", "runs": []}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pair(pool, args.url.rstrip("/"), args.stagger_ms)
        for index in range(args.runs):
            result = {"index": index, **pair(pool, args.url.rstrip("/"), args.stagger_ms)}
            summary["runs"].append(result)
            (args.output / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["all_passed"] = all(item["passed"] for item in summary["runs"])
    summary["medians_seconds"] = {
        name: {
            metric: statistics.median(next(request[metric] for request in run["requests"]
                                           if request["name"] == name)
                                      for run in summary["runs"])
            for metric in ("ttft_seconds", "total_seconds")
        } for name in ("long", "short")
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": summary["all_passed"],
                      "medians_seconds": summary["medians_seconds"]}))


if __name__ == "__main__":
    main()
