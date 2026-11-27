"""Run identical FlashInfer workloads across eager, native, SAVE and LOAD processes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="flashinfer")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--workload", choices=("short", "long"), default="short")
    parser.add_argument("--graph-prefill", action="store_true")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.tokens < 2 or (args.workload == "long" and args.tokens > 14):
        parser.error("tokens must be >=2 and <=14 for the long workload")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "archive"
    summary = {"model": str(Path(args.model).resolve()), "attention": args.attention,
               "graph_prefill": args.graph_prefill,
               "full_prefill": args.full_prefill,
               "prefill_chunk_size": args.prefill_chunk_size,
               "workload": args.workload,
               "tokens": args.tokens, "phases": {}}
    expected = None
    for mode in ("eager", "native", "save", "load"):
        if mode == "load" and not (archive / "ember.json").exists():
            summary["phases"][mode] = {"status": "skipped", "reason": "SAVE archive missing"}
            break
        command = [sys.executable, "-m", "experiments.profile_decode", "--model", args.model,
                   "--mode", mode, "--attention", args.attention, "--tokens", str(args.tokens),
                   "--workload", args.workload]
        if args.graph_prefill:
            command.append("--graph-prefill")
        if args.full_prefill:
            command.append("--full-prefill")
        if args.prefill_chunk_size is not None:
            command.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
        if mode in ("save", "load"):
            command += ["--archive", str(archive)]
        started = time.perf_counter()
        result = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout)
        (output / f"{mode}.stdout.log").write_text(result.stdout)
        (output / f"{mode}.stderr.log").write_text(result.stderr)
        phase = {"returncode": result.returncode,
                 "process_seconds": time.perf_counter() - started}
        if result.returncode == 0:
            payload = json.loads(result.stdout.splitlines()[-1])
            outputs = payload["batches"][1]["token_ids"]
            if expected is None:
                expected = outputs
            phase.update(status="ok", matches_reference=outputs == expected,
                         measured=payload["profile"]["measured_summary"],
                         startup=payload["profile"]["startup_seconds"],
                         foundry_prepare=payload["profile"]["foundry_prepare_seconds"],
                         graph_materialize=payload["profile"]["graph_materialize_seconds"],
                         runtime_flashinfer_plan_seconds=payload["profile"]["runtime_flashinfer_plan_seconds"],
                         runtime_flashinfer_plan_calls=payload["profile"]["runtime_flashinfer_plan_calls"],
                         cuda_peak_allocated_bytes=payload["profile"]["cuda_peak_allocated_bytes"],
                         execution=payload["profile"]["execution"])
        else:
            phase.update(status="error", error=result.stderr[-2000:])
        summary["phases"][mode] = phase
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["all_passed"] = len(summary["phases"]) == 4 and all(
        phase.get("status") == "ok" and phase["matches_reference"]
        for phase in summary["phases"].values()
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"all_passed": summary["all_passed"], "summary": str(output / "summary.json")}))
    raise SystemExit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
