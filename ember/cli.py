"""CLI and small HTTP interface for the single GPU prototype."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _ensure_foundry_hook(mode: str) -> None:
    """Re-exec before importing CUDA so the Foundry driver hook is active."""
    if mode not in ("save", "load"):
        return
    if os.environ.get("EMBER_FOUNDRY_REEXEC") == "1":
        return
    spec = importlib.util.find_spec("foundry.ops")
    if spec is None or spec.origin is None:
        raise RuntimeError("install foundry-core for SAVE/LOAD mode")
    hook = Path(spec.origin).parent / "libcuda_hook.so"
    if not hook.is_file():
        raise RuntimeError(f"Foundry CUDA hook not found: {hook}")
    env = os.environ.copy()
    preload = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = f"{hook}:{preload}" if preload else str(hook)
    env["FOUNDRY_MODE"] = mode
    env["EMBER_FOUNDRY_REEXEC"] = "1"
    os.execve(sys.executable, [sys.executable, "-m", "ember.cli", *sys.argv[1:]], env)


def _prepare_foundry(mode: str, archive: str | None, base_addr: int, region_size: str) -> None:
    if mode not in ("save", "load"):
        return
    import foundry
    import torch

    if mode == "load":
        assert archive is not None
        foundry.ops.set_skip_fatbin_processing(True)
        foundry.ops.load_cuda_modules_and_libraries(archive)
    torch.cuda.init()
    # Older Foundry bindings return None on success; newer ones return bool.
    if foundry.ops.set_allocation_region(base_addr, foundry.parse_size(region_size)) is False:
        raise RuntimeError("Foundry could not reserve the requested GPU address region")
    torch._C._cuda_getCurrentBlasHandle()


def _serve(engine, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            body = b'{"status":"ready"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/generate":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_000_000:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                prompt = payload["prompt"]
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                count = int(payload.get("max_new_tokens", 32))
                result = engine.generate(prompt, count)
                status = 200
            except (ValueError, KeyError, TypeError) as exc:
                result, status = {"error": str(exc)}, 400
            except Exception as exc:
                result, status = {"error": str(exc)}, 500
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        print(f"Ember ready at http://{host}:{port}", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ember single GPU Qwen3 prototype")
    parser.add_argument("--model", required=True, help="local Qwen3 safetensors directory")
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), default="eager")
    parser.add_argument("--archive", help="Foundry graph archive for save/load")
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--max-context", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", default="16GB")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", help="generate once and exit instead of serving HTTP")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    _ensure_foundry_hook(args.mode)
    _prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from .engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, max_batch=args.max_batch,
        max_context=args.max_context, block_size=args.block_size,
        num_blocks=args.num_blocks, dtype=args.dtype,
    )
    if args.prompt is not None:
        try:
            print(json.dumps(engine.generate(args.prompt, args.max_new_tokens), ensure_ascii=False))
        finally:
            engine.close()
    else:
        _serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
