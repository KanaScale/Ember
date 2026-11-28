"""Start a LOAD service, test concurrent HTTP requests, and always stop it."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="flashinfer")
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--graph-prefill", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--boundary-reference", help="batch_suite summary for the long prompt")
    parser.add_argument("--max-context", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=32)
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args()
    if args.boundary_reference and not args.prefill_chunk_size:
        parser.error("--boundary-reference requires --prefill-chunk-size")
    check_command = [sys.executable, "-m", "experiments.http_batch_smoke",
                     "--url", f"http://127.0.0.1:{args.port}"]
    if args.boundary_reference:
        from experiments.batch_smoke import LONG_PROMPT

        reference = json.loads(Path(args.boundary_reference).read_text())
        if not reference.get("all_passed"):
            parser.error("--boundary-reference must be a passing batch_suite summary")
        expected = reference["references"][LONG_PROMPT]
        check_command.extend([
            "--prompt", LONG_PROMPT, "--max-new-tokens", str(len(expected)),
            "--expected-prefix", *map(str, expected),
            "--min-chunk-steps", "8",
        ])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    command = [sys.executable, "-m", "ember.cli", "--model", args.model,
               "--mode", "load", "--attention", args.attention,
               "--archive", args.archive, "--max-batch", "4",
               "--max-context", str(args.max_context), "--block-size", "16",
               "--num-blocks", str(args.num_blocks), "--port", str(args.port)]
    if args.full_prefill:
        command.append("--full-prefill")
    if args.graph_prefill:
        command.append("--graph-prefill")
    if args.prefill_chunk_size is not None:
        command.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
        command.extend(["--chunk-attention", args.chunk_attention])
    with (output / "http_server.stdout.log").open("w") as stdout, \
         (output / "http_server.stderr.log").open("w") as stderr:
        server = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"LOAD server exited with code {server.returncode}")
                try:
                    with urlopen(f"{url}/health", timeout=1) as response:
                        if json.load(response).get("status") == "ready":
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise TimeoutError("LOAD server did not become ready")
            result = subprocess.run(check_command, text=True, capture_output=True, timeout=120)
            (output / "http_batch.json").write_text(result.stdout)
            (output / "http_batch.stderr.log").write_text(result.stderr)
            if result.returncode:
                raise RuntimeError(f"HTTP batch check failed with code {result.returncode}")
            print(result.stdout.strip())
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
