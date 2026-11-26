"""Run independent-process correctness phases and preserve diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(name: str, command: list[str], directory: Path, timeout: int) -> dict:
    started = time.monotonic()
    outcome = {"command": command, "status": "error"}
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
        (directory / f"{name}.stdout.log").write_text(result.stdout)
        (directory / f"{name}.stderr.log").write_text(result.stderr)
        outcome["returncode"] = result.returncode
        if result.returncode == 0:
            for line in reversed(result.stdout.splitlines()):
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and "token_ids" in payload:
                    outcome.update(status="ok", token_ids=payload["token_ids"], text=payload.get("text"))
                    break
            else:
                outcome["error"] = "no generation JSON in stdout"
        else:
            outcome["error"] = result.stderr[-2000:]
    except subprocess.TimeoutExpired as exc:
        (directory / f"{name}.stdout.log").write_text((exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        (directory / f"{name}.stderr.log").write_text((exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        outcome["error"] = f"timeout after {timeout} seconds"
    outcome["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    archive = directory / "archive"
    summary = {
        "model": str(Path(args.model).resolve()), "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "phases": {},
    }

    def phase(name: str, command: list[str]) -> None:
        summary["phases"][name] = run(name, command, directory, args.timeout)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    common = ["--model", args.model, "--prompt", args.prompt,
              "--max-new-tokens", str(args.max_new_tokens), "--max-batch", "1",
              "--max-context", "32", "--num-blocks", "16"]
    phase("hf", [sys.executable, "-m", "experiments.hf_reference", "--model", args.model,
                 "--prompt", args.prompt, "--max-new-tokens", str(args.max_new_tokens)])
    for name in ("eager", "native", "save"):
        command = [sys.executable, "-m", "ember.cli", *common, "--mode", name]
        if name == "save":
            command.extend(["--archive", str(archive)])
        phase(name, command)
    if (archive / "ember.json").exists():
        phase("load", [sys.executable, "-m", "ember.cli", *common,
                       "--mode", "load", "--archive", str(archive)])
    else:
        summary["phases"]["load"] = {"status": "skipped", "reason": "SAVE archive incomplete"}

    tokens = {name: result["token_ids"] for name, result in summary["phases"].items()
              if result.get("status") == "ok"}
    summary["matches_reference"] = {
        name: value == tokens["hf"] for name, value in tokens.items() if "hf" in tokens and name != "hf"
    }
    summary["all_passed"] = (
        all(result.get("status") == "ok" for result in summary["phases"].values())
        and all(summary["matches_reference"].values())
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"summary": str(directory / "summary.json"), "all_passed": summary["all_passed"]}))
    raise SystemExit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
