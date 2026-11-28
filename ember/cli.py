"""CLI and small HTTP interface for the single GPU prototype."""

from __future__ import annotations

import argparse
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .persistence import ensure_foundry_hook, prepare_foundry


def _make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                payload = {"status": "ready"}
            elif self.path == "/stats":
                payload = engine.execution_stats()
            elif self.path == "/profile":
                try:
                    payload = engine.profile_report()
                except RuntimeError:
                    self.send_error(409, "start Ember with --profile")
                    return
            else:
                self.send_error(404)
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path not in ("/generate", "/generate_stream"):
                self.send_error(404)
                return
            streaming = self.path == "/generate_stream"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_000_000:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                prompt = payload["prompt"]
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                count = int(payload.get("max_new_tokens", 32))
                if streaming:
                    events = engine.generate_stream(prompt, count)
                else:
                    result = engine.generate(prompt, count)
                status = 200
            except (ValueError, KeyError, TypeError) as exc:
                result, status = {"error": str(exc)}, 400
            except Exception as exc:
                result, status = {"error": str(exc)}, 500
            if streaming and status == 200:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for token_ids in events:
                        data = json.dumps({"output_ids": token_ids}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    try:
                        data = json.dumps({"error": str(exc)}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _serve(engine, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), _make_handler(engine))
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
    parser.add_argument("--attention", choices=("torch", "flashinfer"), default="torch")
    parser.add_argument("--graph-prefill", action="store_true",
                        help="replay FlashInfer one-token graphs during prefill and mixed steps")
    parser.add_argument("--full-prefill", action="store_true",
                        help="compute each newly admitted prompt in one causal forward")
    parser.add_argument("--prefill-chunk-size", type=int,
                        help="prefill at most this many prompt tokens per worker turn")
    parser.add_argument("--chunk-attention", choices=("torch", "flashinfer"), default="torch",
                        help="attention kernel for chunk prefill")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0), default=0x400000000000)
    parser.add_argument("--region-size", default="16GB")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", help="generate once and exit instead of serving HTTP")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--profile", action="store_true",
                        help="collect per-request internal timing for diagnostics")
    args = parser.parse_args(argv)
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")
    ensure_foundry_hook(args.mode, "ember.cli")
    prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from .engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, max_batch=args.max_batch,
        max_context=args.max_context, block_size=args.block_size,
        num_blocks=args.num_blocks, dtype=args.dtype, attention_backend=args.attention,
        graph_prefill=args.graph_prefill,
        full_prefill=args.full_prefill,
        prefill_chunk_size=args.prefill_chunk_size,
        chunk_attention_backend=args.chunk_attention,
        profile=args.profile,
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
