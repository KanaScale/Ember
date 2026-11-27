"""Repeat paired long/short request measurements in alternating order."""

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
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--prefill-chunk-size", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.pairs < 1 or args.prefill_chunk_size < 1:
        parser.error("pairs and prefill chunk size must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"model": args.model, "pairs": args.pairs,
               "prefill_chunk_size": args.prefill_chunk_size, "runs": []}

    for pair in range(args.pairs):
        order = ("full", "chunk") if pair % 2 == 0 else ("chunk", "full")
        for strategy in order:
            name = f"pair{pair}-{strategy}"
            command = [sys.executable, "-m", "experiments.mixed_prefill_profile",
                       "--model", args.model]
            if strategy == "full":
                command.append("--full-prefill")
            else:
                command.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
            result = subprocess.run(command, text=True, capture_output=True,
                                    timeout=args.timeout)
            (output / f"{name}.stdout.log").write_text(result.stdout)
            (output / f"{name}.stderr.log").write_text(result.stderr)
            run = {"pair": pair, "strategy": strategy, "returncode": result.returncode}
            if result.returncode == 0:
                payload = json.loads(result.stdout.splitlines()[-1])
                run.update(
                    passed=payload["passed"],
                    long_ttft_seconds=payload["requests"]["long"]["ttft_seconds"],
                    short_ttft_seconds=payload["requests"]["short"]["ttft_seconds"],
                    short_total_seconds=payload["requests"]["short"]["total_seconds"],
                    mixed_chunk_decode_steps=payload["mixed_chunk_decode_steps_delta"],
                )
            else:
                run.update(passed=False, error=result.stderr[-2000:])
            summary["runs"].append(run)
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            if not run["passed"]:
                raise RuntimeError(f"{name} failed; see {output}")

    summary["medians"] = {
        strategy: {
            metric: statistics.median(run[metric] for run in summary["runs"]
                                      if run["strategy"] == strategy)
            for metric in ("long_ttft_seconds", "short_ttft_seconds",
                           "short_total_seconds")
        }
        for strategy in ("full", "chunk")
    }
    summary["paired_deltas"] = [
        {
            "pair": pair,
            **{
                metric: next(run[metric] for run in summary["runs"]
                             if run["pair"] == pair and run["strategy"] == "chunk")
                        - next(run[metric] for run in summary["runs"]
                               if run["pair"] == pair and run["strategy"] == "full")
                for metric in ("long_ttft_seconds", "short_ttft_seconds",
                               "short_total_seconds")
            },
        }
        for pair in range(args.pairs)
    ]
    summary["all_passed"] = True
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"all_passed": True, "summary": str(output / "summary.json")}))


if __name__ == "__main__":
    main()
