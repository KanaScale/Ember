"""Capture short native SGLang GPU traces for the TP2 AllReduce screen."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from experiments.run_sglang_custom_ar_screen import (
    assert_port_free,
    stop_server,
    wait_gpus_empty,
    wait_ready,
    allocation,
)
from experiments.sglang_samehost_throughput import batch


def check_allocation(allocation_id: str, kind: str, gpu_ids: list[str]) -> dict:
    return allocation(allocation_id, gpu_ids, kind)


def profile_request(url: str, endpoint: str, body: dict | None = None,
                    admin_key: str | None = None) -> None:
    headers = {"Content-Type": "application/json"}
    if admin_key:
        headers["Authorization"] = f"Bearer {admin_key}"
    request = Request(
        url + endpoint, method="POST",
        data=json.dumps(body or {}).encode(),
        headers=headers,
    )
    with urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"{endpoint}: HTTP {response.status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    allocation_group = parser.add_mutually_exclusive_group(required=True)
    allocation_group.add_argument("--claim-id")
    allocation_group.add_argument("--reservation-id")
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("run on the SGLang server host")
    source = json.loads(args.source_summary.read_text(encoding="utf-8"))
    if not source["all_passed"] or source["gpu_ids"] != args.gpus:
        parser.error("source screen is incomplete or uses different GPUs")
    if not 1 <= args.concurrency <= max(source.get("concurrency", [1, 8, 32])):
        parser.error("profiling concurrency exceeds source workload")
    arms = [source["arms"][0], source["arms"][1]]
    if [item["mode"] for item in arms] != ["custom", source.get("baseline", "nccl")]:
        parser.error("expected a custom then baseline screen")
    allocation_id = args.claim_id or args.reservation_id
    kind = "claim" if args.claim_id else "reservation"
    check_allocation(allocation_id, kind, args.gpus)
    args.output.mkdir(parents=True, exist_ok=False)
    url = source["url"]
    port = int(url.rsplit(":", 1)[1])
    env = os.environ.copy()
    env.update(source["server_env"])
    env["PYTHONUNBUFFERED"] = "1"
    # Newer SGLang versions require an admin key for profiling endpoints.
    admin_key = secrets.token_urlsafe(32)
    env["SGLANG_ADMIN_API_KEY"] = admin_key
    summary = {"allocation_id": allocation_id, "allocation_kind": kind,
               "gpu_ids": args.gpus,
               "source_summary": str(args.source_summary), "arms": []}
    for source_arm in arms:
        lease = check_allocation(allocation_id, kind, args.gpus)
        end = datetime.fromisoformat(lease["end"])
        remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
        if remaining < 600:
            raise TimeoutError("insufficient allocation time for profiling arm")
        assert_port_free(port)
        mode = source_arm["mode"]
        directory = args.output / mode
        trace_dir = directory / "trace"
        trace_dir.mkdir(parents=True)
        record = {"mode": mode, "server_command": source_arm["server_command"],
                  "trace_dir": str(trace_dir), "passed": False}
        summary["arms"].append(record)
        with (directory / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                source_arm["server_command"], cwd=Path(__file__).resolve().parents[1],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
            try:
                wait_ready(url, server, time.monotonic() + min(900, remaining), ready_path="/health")
                if (end - datetime.now(end.tzinfo)).total_seconds() - 120 < 480:
                    raise TimeoutError("allocation nearly over before profiler requests")
                profile_request(url, "/start_profile", {
                    "output_dir": str(trace_dir), "activities": ["GPU"],
                    "with_stack": False, "record_shapes": False,
                    "profile_id": mode,
                }, admin_key=admin_key)
                time.sleep(1)
                try:
                    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                        result = batch(pool, url, args.concurrency, 16, None)
                finally:
                    profile_request(url, "/stop_profile", admin_key=admin_key)
                record["concurrency"] = args.concurrency
                record["token_ids_by_request"] = [r["token_ids"] for r in result["requests"]]
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline and not list(trace_dir.rglob("*.json*")):
                    time.sleep(1)
                record["trace_files"] = [str(path) for path in trace_dir.rglob("*.json*")]
                if not record["trace_files"]:
                    raise RuntimeError(f"no profiler trace for {mode}")
                record["passed"] = True
            finally:
                stop_server(server)
                wait_gpus_empty(args.gpus)
                (args.output / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print(f"{mode}: stopped; trace={record.get('trace_files')}", flush=True)
    summary["all_passed"] = all(item["passed"] for item in summary["arms"])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
