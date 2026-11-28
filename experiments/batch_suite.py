"""Compare grouped Ember runs with independent Hugging Face references."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .batch_smoke import BOUNDARY_GROUPS, GROUPS


def _run(name: str, command: list[str], output: Path, timeout: int) -> dict:
    started = time.monotonic()
    record = {"command": command}
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        (output / f"{name}.stdout.log").write_text(completed.stdout)
        (output / f"{name}.stderr.log").write_text(completed.stderr)
        record["returncode"] = completed.returncode
        if completed.returncode != 0:
            record.update(status="error", error=completed.stderr[-2000:])
        else:
            for line in reversed(completed.stdout.splitlines()):
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and ("token_ids" in payload or "groups" in payload):
                    record.update(status="ok", payload=payload)
                    break
            else:
                record.update(status="error", error="no result JSON in stdout")
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        (output / f"{name}.stdout.log").write_text(stdout)
        (output / f"{name}.stderr.log").write_text(stderr)
        record.update(status="error", error=f"timeout after {timeout} seconds")
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--graph-prefill", action="store_true")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch")
    args = parser.parse_args()
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "archive"
    groups = BOUNDARY_GROUPS if args.boundary else GROUPS
    summary: dict = {"model": str(Path(args.model).resolve()), "attention": args.attention,
                     "graph_prefill": args.graph_prefill,
                     "full_prefill": args.full_prefill,
                     "prefill_chunk_size": args.prefill_chunk_size,
                     "chunk_attention": args.chunk_attention,
                     "boundary": args.boundary,
                     "phases": {}, "references": {}}

    def phase(name: str, command: list[str]) -> dict:
        record = _run(name, command, output, args.timeout)
        summary["phases"][name] = record
        (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        return record

    unique_prompts = list(dict.fromkeys(prompt for group in groups for prompt in group))
    for index, prompt in enumerate(unique_prompts):
        record = phase(f"hf_{index}", [
            sys.executable, "-m", "experiments.hf_reference", "--model", args.model,
            "--prompt", prompt, "--max-new-tokens", "4",
        ])
        if record["status"] == "ok":
            summary["references"][prompt] = record["payload"]["token_ids"]
    for mode in ("eager", "native", "save", "load"):
        if mode == "load" and not (archive / "ember.json").exists():
            summary["phases"][mode] = {"status": "skipped", "reason": "SAVE archive incomplete"}
            continue
        command = [sys.executable, "-m", "experiments.batch_smoke", "--model", args.model,
                   "--mode", mode, "--attention", args.attention]
        if args.boundary:
            command.append("--boundary")
        if args.graph_prefill:
            command.append("--graph-prefill")
        if args.full_prefill:
            command.append("--full-prefill")
        if args.prefill_chunk_size is not None:
            command.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
            command.extend(["--chunk-attention", args.chunk_attention])
        if mode in ("save", "load"):
            command.extend(["--archive", str(archive)])
        record = phase(mode, command)
        if record["status"] != "ok":
            continue
        payload = record["payload"]
        correct = all(
            tokens == summary["references"].get(prompt)
            for group in payload["groups"]
            for prompt, tokens in zip(group["prompts"], group["token_ids"])
        )
        stats = payload["stats"]
        seen_batches = {int(size) for size, count in stats["planned_batch_sizes"].items() if count}
        seen_graphs = {int(size) for size, count in stats["graph_replay_buckets"].items() if count}
        expected_batches = ({1} if args.prefill_chunk_size else {2, 3}) if args.boundary else ({1} if args.prefill_chunk_size else {1, 2, 4})
        # The mixed-length group has no all-decode batch-2 step: its two
        # requests reach decode at different times, so only buckets 4 and 1 replay.
        expected_graphs = ({1} if args.prefill_chunk_size else ({2, 4} if args.full_prefill else {1, 4})) if args.boundary else ({1} if args.prefill_chunk_size else {1, 2, 4})
        record["checks"] = {
            "matches_hf": correct,
            "planned_batches": expected_batches <= seen_batches,
            "replayed_buckets": mode == "eager" or expected_graphs <= seen_graphs,
            "all_blocks_released": payload["free_blocks"] == (31 if args.boundary else 15),
            "chunk_prefill_used": not args.prefill_chunk_size or stats["chunk_prefill_steps"] > 0,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    summary["all_passed"] = all(
        record.get("status") == "ok" and all(record.get("checks", {}).values())
        for name, record in summary["phases"].items() if not name.startswith("hf_")
    ) and len(summary["references"]) == len(unique_prompts)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"all_passed": summary["all_passed"], "summary": str(output / "summary.json")}))
    raise SystemExit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
