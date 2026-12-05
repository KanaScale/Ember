"""Scheduler-guarded, bounded server-side validation subprocess."""
import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or not set(args.gpus).issubset({str(i) for i in range(8)}):
        raise ValueError("explicit command and physical GPU IDs 0-7 required")
    args.output.mkdir(parents=True, exist_ok=False)
    status = json.loads(subprocess.check_output(["/usr/local/bin/scheduler", "status", "--gpus", *args.gpus]))
    (args.output / "scheduler-before.json").write_text(json.dumps(status, indent=2))
    now = datetime.now(timezone.utc)
    leases = [a for a in status.get("my_allocations", [])
              if set(args.gpus).issubset(set(a.get("active_gpu_ids", [])))
              and a["state"] == "active" and datetime.fromisoformat(a["start"]) <= now
              and (datetime.fromisoformat(a["end"]) - now).total_seconds() > args.seconds + 30]
    if not leases:
        raise RuntimeError("no current allocation with enough remaining time; acquire before running")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    uuids = {line.split(",")[1].strip() for line in devices.splitlines() if line.split(",")[0].strip() in args.gpus}
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    if any(line.split(",")[0].strip() in uuids for line in processes.splitlines()):
        raise RuntimeError("allocated GPUs have an existing process; refusing overlap")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=",".join(args.gpus), OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    command = args.command[1:] if args.command[0] == "--" else args.command
    started = time.monotonic()
    record = {"command": command, "lease": leases[0], "gpus": args.gpus, "exit_code": None}
    with (args.output / "process.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            record["exit_code"] = process.wait(timeout=args.seconds)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            raise
        finally:
            record["wall_seconds"] = time.monotonic() - started
            (args.output / "job.json").write_text(json.dumps(record, indent=2))
            # The caller reuses its reserve. Never cancel it at job completion.
            (args.output / "scheduler-after.json").write_bytes(subprocess.check_output(
                ["/usr/local/bin/scheduler", "status", "--gpus", *args.gpus]))
    if record["exit_code"]:
        raise SystemExit(record["exit_code"])


if __name__ == "__main__":
    main()
