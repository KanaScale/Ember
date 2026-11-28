"""Repeat vLLM streaming measurements in independent processes."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--stagger-ms", type=float, default=10.0)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--expected-module-root")
    args = parser.parse_args()
    if args.runs < 1 or args.timeout < 1 or args.stagger_ms < 0:
        parser.error("runs and timeout must be positive; stagger-ms must be nonnegative")
    expected_root = (Path(args.expected_module_root).resolve()
                     if args.expected_module_root else None)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"model": args.model, "runs_requested": args.runs,
               "stagger_ms": args.stagger_ms,
               "expected_module_root": str(expected_root) if expected_root else None,
               "runs": []}

    for index in range(args.runs):
        result_path = output / f"run{index}.json"
        command = [sys.executable, "-m", "experiments.vllm_stream_profile",
                   "--model", args.model, "--output", str(result_path),
                   "--stagger-ms", str(args.stagger_ms)]
        try:
            result = subprocess.run(command, text=True, capture_output=True,
                                    timeout=args.timeout)
            stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
            returncode = None
        (output / f"run{index}.stdout.log").write_text(stdout)
        (output / f"run{index}.stderr.log").write_text(stderr)
        run = {"index": index, "returncode": returncode, "passed": False}
        if returncode == 0 and result_path.exists():
            payload = json.loads(result_path.read_text())
            module = Path(payload["vllm_module"]).resolve()
            run.update(
                passed=bool(payload["passed"])
                       and (expected_root is None or module.is_relative_to(expected_root)),
                vllm_version=payload["vllm_version"],
                vllm_module=str(module),
                actual_stagger_ms=payload["actual_stagger_ms"],
                ready_seconds=payload["ready_seconds"],
                measured_seconds=payload["measured_seconds"],
                requests=payload["requests"],
            )
        else:
            run["error"] = stderr[-2000:] or f"run did not write {result_path}"
        summary["runs"].append(run)
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        if not run["passed"]:
            raise RuntimeError(f"run{index} failed or imported the wrong vLLM source; see {output}")

    summary["medians"] = {
        name: {
            metric: statistics.median(
                next(request[metric] for request in run["requests"] if request["name"] == name)
                for run in summary["runs"]
            )
            for metric in ("ttft_seconds", "total_seconds")
        }
        for name in ("long", "short")
    }
    summary["all_passed"] = True
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"all_passed": True, "summary": str(output / "summary.json")}))


if __name__ == "__main__":
    main()
