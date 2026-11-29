"""Run an alternating native SGLang Custom AllReduce screen on allocated GPUs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def allocation(reservation_id: str, gpu_ids: list[str], kind: str = "reservation") -> dict:
    state = json.loads(subprocess.check_output(["scheduler", "status"], text=True))
    lease = next((item for item in state["my_allocations"]
                  if item["id"] == reservation_id), None)
    now = datetime.fromisoformat(state["now"])
    if (lease is None or lease["kind"] != kind or lease["state"] != "active"
            or set(lease["gpu_ids"]) != set(gpu_ids)
            or not datetime.fromisoformat(lease["start"]) <= now < datetime.fromisoformat(lease["end"])):
        raise RuntimeError("the requested GPU reservation is not active now")
    if not state["monitor"]["fresh"]:
        raise RuntimeError("GPU process monitor is stale")
    if any(state["monitor"]["processes"].get(gpu_id) for gpu_id in gpu_ids):
        raise RuntimeError("reserved GPU still has a process; wait for it to exit")
    return lease


def wait_ready(url: str, server: subprocess.Popen, deadline: float,
               ready_path: str = "/model_info", poll_seconds: float = 1) -> None:
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang exited before ready: code {server.returncode}")
        try:
            with urlopen(url + ready_path, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            time.sleep(poll_seconds)
    raise TimeoutError("SGLang did not become ready")


def assert_port_free(port: int) -> None:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            raise RuntimeError(f"port {port} already has a listener")
    except OSError:
        pass


def stop_server(server: subprocess.Popen) -> None:
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait(timeout=20)
    # The launcher can exit before its GPU workers; clear the whole session.
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def wait_gpus_empty(gpu_ids: list[str], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = json.loads(subprocess.check_output(["scheduler", "status"], text=True))
        monitor = state["monitor"]
        if monitor["fresh"] and not any(monitor["processes"].get(gpu_id)
                                        for gpu_id in gpu_ids):
            return
        time.sleep(1)
    raise RuntimeError("GPU worker processes remain after server shutdown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument("--reservation-id")
    leases.add_argument("--claim-id")
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31883)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--all-graph-sizes", action="store_true")
    parser.add_argument("--baseline", choices=("nccl", "torch-symm"), default="nccl")
    args = parser.parse_args()
    if (sys.platform != "linux" or args.runs < 1 or len(args.gpus) not in (2, 4)
            or len(set(args.gpus)) != len(args.gpus) or any(n < 1 for n in args.concurrency)):
        parser.error("run on h20 Linux with positive --runs")
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error("model directory lacks model.safetensors.index.json")
    lease_id = args.reservation_id or args.claim_id
    lease_kind = "reservation" if args.reservation_id else "claim"
    lease = allocation(lease_id, args.gpus, lease_kind)
    end = datetime.fromisoformat(lease["end"])
    seconds_left = (end - datetime.fromisoformat(json.loads(
        subprocess.check_output(["scheduler", "status"], text=True))["now"])).total_seconds()
    if seconds_left < 600:
        parser.error("less than ten minutes remain in reservation")
    args.output.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{args.port}"
    suite = Path(__file__).with_name("sglang_samehost_throughput.py")
    summary = {
        "reservation_id": lease_id, "allocation_kind": lease_kind, "gpu_ids": args.gpus,
        "tp_size": len(args.gpus), "concurrency": args.concurrency,
        "reservation_start": lease["start"], "reservation_end": lease["end"],
        "model": str(args.model.resolve()), "sglang_version": importlib.metadata.version("sglang"),
        "python": sys.executable, "url": url, "baseline": args.baseline, "arms": [],
    }
    server_base = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(args.model), "--tp-size", str(len(args.gpus)),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "bfloat16", "--context-length", "256",
        "--max-running-requests", str(max(args.concurrency)), "--mem-fraction-static", "0.6",
        "--disable-radix-cache", "--attention-backend", "flashinfer",
        "--cuda-graph-backend-decode", "full",
        "--cuda-graph-backend-prefill", "disabled",
        "--cuda-graph-max-bs-decode", str(max(args.concurrency)),
        "--cuda-graph-bs-decode", *map(str, range(1, max(args.concurrency) + 1)
                                      if args.all_graph_sizes else args.concurrency),
        "--enforce-disable-flashinfer-allreduce-fusion",
    ]
    if args.all_graph_sizes:
        server_base.append("--disable-cuda-graph-padding")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    env["PYTHONUNBUFFERED"] = "1"
    env["SGLANG_ENABLE_PCIE_IPC_ALLREDUCE"] = "0"
    env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "0"
    env.pop("EMBER_FOUNDRY_CUSTOM_AR_PROBE", None)
    env.pop("EMBER_BATCH_DIAGNOSTIC", None)
    summary["server_env"] = {
        name: env[name] for name in ("CUDA_VISIBLE_DEVICES", "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",
                                    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION")
    }
    reference: Path | None = None
    for index, mode in enumerate(("custom", args.baseline, args.baseline, "custom")):
        allocation(lease_id, args.gpus, lease_kind)
        remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
        if remaining < 300:
            raise TimeoutError("not enough reservation time for another arm")
        assert_port_free(args.port)
        arm_dir = args.output / f"arm{index}-{mode}"
        arm_dir.mkdir()
        communication_flags = (
            [] if mode == "custom" else
            ["--disable-custom-all-reduce", "--enable-torch-symm-mem"]
            if mode == "torch-symm" else ["--disable-custom-all-reduce"]
        )
        command = server_base + communication_flags
        record = {"index": index, "mode": mode, "server_command": command,
                  "client_command": None, "passed": False}
        summary["arms"].append(record)
        with (arm_dir / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                                      stdout=log, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
            try:
                # Qwen3-32B cold shard loading alone can exceed four minutes.
                # Keep a hard cap while also honoring the reservation margin.
                wait_ready(url, server, time.monotonic() + min(900, remaining), ready_path="/health")
                remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
                if remaining < 60:
                    raise TimeoutError("reservation is nearly over after server startup")
                client = [sys.executable, str(suite), "--url", url,
                          "--expected-hostname", os.uname().nodename,
                          "--output", str(arm_dir / "measure"), "--runs", str(args.runs),
                          "--concurrency", *map(str, args.concurrency)]
                if reference is not None:
                    client.extend(["--reference", str(reference)])
                record["client_command"] = client
                print(f"arm {index}: {mode} ready; measuring", flush=True)
                with (arm_dir / "client.log").open("w", encoding="utf-8") as client_log:
                    subprocess.run(client, check=True, stdout=client_log,
                                   stderr=subprocess.STDOUT, timeout=min(600, remaining))
                result = json.loads((arm_dir / "measure" / "summary.json").read_text())
                record["medians_by_concurrency"] = result["medians_by_concurrency"]
                record["passed"] = bool(result["all_passed"])
                record["all_outputs_match_reference"] = bool(
                    result["all_outputs_match_reference"])
                if reference is None:
                    reference = arm_dir / "measure" / "summary.json"
            finally:
                stop_server(server)
                (args.output / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                wait_gpus_empty(args.gpus)
                print(f"arm {index}: server stopped", flush=True)
    summary["all_passed"] = all(item["passed"] for item in summary["arms"])
    summary["all_outputs_match_reference"] = all(
        item["all_outputs_match_reference"] for item in summary["arms"])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"all_passed": summary["all_passed"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
