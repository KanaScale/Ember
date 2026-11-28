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
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--compare-chunk-backends", action="store_true",
                        help="pair PyTorch chunk against FlashInfer chunk instead of full prefill")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--stagger-ms", type=float, default=0.0)
    args = parser.parse_args()
    if args.pairs < 1 or args.prefill_chunk_size < 1:
        parser.error("pairs and prefill chunk size must be positive")
    if args.stagger_ms < 0:
        parser.error("--stagger-ms must be nonnegative")
    if args.compare_chunk_backends and args.chunk_attention != "torch":
        parser.error("--chunk-attention is ignored when comparing chunk backends")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    baseline, candidate = (("chunk_torch", "chunk_flashinfer")
                           if args.compare_chunk_backends else ("full", "chunk"))
    summary = {"model": args.model, "pairs": args.pairs,
               "prefill_chunk_size": args.prefill_chunk_size,
               "chunk_attention": args.chunk_attention,
               "comparison": f"{candidate} minus {baseline}",
               "stagger_ms": args.stagger_ms,
               "plan_timing_boundary": "CPU wall time for page metadata, tensor creation and FlashInfer wrapper.plan; GPU work may be asynchronous",
               "runs": []}

    for pair in range(args.pairs):
        order = (baseline, candidate) if pair % 2 == 0 else (candidate, baseline)
        for strategy in order:
            name = f"pair{pair}-{strategy}"
            command = [sys.executable, "-m", "experiments.mixed_prefill_profile",
                       "--model", args.model, "--stagger-ms", str(args.stagger_ms)]
            if strategy == "full":
                command.append("--full-prefill")
            else:
                backend = (strategy.removeprefix("chunk_") if args.compare_chunk_backends
                           else args.chunk_attention)
                command.extend(["--prefill-chunk-size", str(args.prefill_chunk_size),
                                "--chunk-attention", backend])
            result = subprocess.run(command, text=True, capture_output=True,
                                    timeout=args.timeout)
            (output / f"{name}.stdout.log").write_text(result.stdout)
            (output / f"{name}.stderr.log").write_text(result.stderr)
            run = {"pair": pair, "strategy": strategy, "returncode": result.returncode}
            try:
                payload = json.loads(result.stdout.splitlines()[-1])
            except (IndexError, json.JSONDecodeError):
                payload = None
            if payload is not None:
                run.update(
                    passed=payload["passed"] and result.returncode == 0,
                    correctness_passed=payload["correctness_passed"],
                    overlap_observed=payload["overlap_observed"],
                    long_ttft_seconds=payload["requests"]["long"]["ttft_seconds"],
                    short_ttft_seconds=payload["requests"]["short"]["ttft_seconds"],
                    short_total_seconds=payload["requests"]["short"]["total_seconds"],
                    mixed_chunk_decode_steps=payload["mixed_chunk_decode_steps_delta"],
                    chunk_attention_plan_calls=payload["chunk_attention_plan_calls_delta"],
                    chunk_attention_plan_seconds=payload["chunk_attention_plan_seconds_delta"],
                    chunk_attention_plan_stages_seconds=payload["chunk_attention_plan_stages_seconds_delta"],
                    actual_stagger_ms=payload["actual_stagger_ms"],
                    token_ids=payload["token_ids"],
                )
                if result.returncode != 0:
                    run["error"] = result.stderr[-2000:]
            else:
                run.update(passed=False, error=result.stderr[-2000:])
            summary["runs"].append(run)
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            if not run["passed"]:
                raise RuntimeError(f"{name} failed; see {output}")

        pair_runs = [run for run in summary["runs"] if run["pair"] == pair]
        if pair_runs[0]["token_ids"] != pair_runs[1]["token_ids"]:
            summary["all_passed"] = False
            summary["error"] = f"pair{pair} produced different token sequences"
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            raise RuntimeError(f"pair{pair} token mismatch; see {output}")

    summary["medians"] = {
        strategy: {
            metric: statistics.median(run[metric] for run in summary["runs"]
                                      if run["strategy"] == strategy)
            for metric in ("long_ttft_seconds", "short_ttft_seconds",
                           "short_total_seconds", "chunk_attention_plan_seconds",
                           "chunk_attention_plan_calls")
        }
        for strategy in (baseline, candidate)
    }
    summary["plan_stage_medians_seconds"] = {
        strategy: {
            stage: statistics.median(
                run["chunk_attention_plan_stages_seconds"][stage]
                for run in summary["runs"] if run["strategy"] == strategy
            )
            for stage in ("metadata", "tensor", "wrapper_plan")
        }
        for strategy in (baseline, candidate)
    }
    summary["paired_deltas"] = [
        {
            "pair": pair,
            **{
                metric: next(run[metric] for run in summary["runs"]
                             if run["pair"] == pair and run["strategy"] == candidate)
                        - next(run[metric] for run in summary["runs"]
                               if run["pair"] == pair and run["strategy"] == baseline)
                for metric in ("long_ttft_seconds", "short_ttft_seconds",
                               "short_total_seconds", "chunk_attention_plan_seconds",
                               "chunk_attention_plan_calls", "actual_stagger_ms")
            },
        }
        for pair in range(args.pairs)
    ]
    summary["all_passed"] = True
    summary["all_chunk_runs_overlapped"] = all(
        run["overlap_observed"] for run in summary["runs"]
        if run["strategy"] != "full"
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"all_passed": True, "summary": str(output / "summary.json")}))


if __name__ == "__main__":
    main()
