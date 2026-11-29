"""Capture short native SGLang GPU traces for the TP2 AllReduce screen."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from experiments.run_sglang_custom_ar_screen import (
    assert_port_free,
    stop_server,
    wait_gpus_empty,
    wait_ready,
)
from experiments.sglang_samehost_throughput import generate


def check_allocation(allocation_id: str, kind: str, gpu_ids: list[str]) -> None:
    state = json.loads(subprocess.check_output(["scheduler", "status"], text=True))
    lease = next((item for item in state["my_allocations"]
                  if item["id"] == allocation_id), None)
    if (lease is None or lease["kind"] != kind or lease["state"] != "active"
            or set(lease["gpu_ids"]) != set(gpu_ids)):
        raise RuntimeError("requested GPU allocation is not active on the specified devices")
    if kind == "reservation":
        now = datetime.fromisoformat(state["now"])
        if not datetime.fromisoformat(lease["start"]) <= now < datetime.fromisoformat(lease["end"]):
            raise RuntimeError("requested GPU reservation is outside its time window")
    monitor = state["monitor"]
    if not monitor["fresh"] or any(monitor["processes"].get(gpu_id) for gpu_id in gpu_ids):
        raise RuntimeError("reserved GPUs have processes or stale monitor data")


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
    parser.add_argument("--gpus", nargs=2, required=True)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("run on the SGLang server host")
    source = json.loads(args.source_summary.read_text(encoding="utf-8"))
    if not source["all_passed"] or source["gpu_ids"] != args.gpus:
        parser.error("source screen is incomplete or uses different GPUs")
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
        check_allocation(allocation_id, kind, args.gpus)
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
                wait_ready(url, server, time.monotonic() + 900)
                profile_request(url, "/start_profile", {
                    "output_dir": str(trace_dir), "activities": ["CPU", "GPU"],
                    "with_stack": False, "record_shapes": False,
                    "profile_id": mode,
                }, admin_key=admin_key)
                time.sleep(1)
                try:
                    result = generate(url, 16)
                finally:
                    profile_request(url, "/stop_profile", admin_key=admin_key)
                record["token_ids"] = result["token_ids"]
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
