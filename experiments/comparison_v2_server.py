"""Ember HTTP arm with in-memory request stage events for comparison-v2."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import socket
import threading
import time


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = {}

    def add(self, request_id, phase, *, token_count=None):
        with self.lock:
            self.events.setdefault(request_id, []).append({
                "phase": phase, "time_ns": time.monotonic_ns(),
                "token_count": token_count})

    def snapshot(self):
        with self.lock:
            return {key: list(value) for key, value in self.events.items()}


class Server(ThreadingHTTPServer):
    request_queue_size = 256


def trace_engine(engine, recorder):
    original_rpc = engine._rpc
    original_publish = engine._publish
    first = set()

    def rpc(op, **kwargs):
        if op == "prefill_batch":
            keys = [chunk.request_id for chunk in kwargs["chunks"]]
        elif op == "execute":
            keys = [task.request_id for task in kwargs["plan"].tasks]
        else:
            keys = []
        for key in keys:
            if key not in first:
                first.add(key)
                recorder.add(key, "tf_first_execution_submitted")
        return original_rpc(op, **kwargs)

    def publish(sampled, completed):
        for key, request in sampled.items():
            recorder.add(key, "tk_engine_result_available",
                         token_count=len(request.generated))
        return original_publish(sampled, completed)

    engine._rpc = rpc
    engine._publish = publish


def handler_for(engine, recorder):
    from ember.scheduling.scheduler import Request as EngineRequest

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                payload = {"status": engine.state}
                status = 200 if engine.state == "ready" else 503
            elif self.path == "/stats":
                payload, status = engine.execution_stats(), 200
            elif self.path == "/comparison_trace":
                payload, status = recorder.snapshot(), 200
            else:
                self.send_error(404)
                return
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/generate_stream":
                self.send_error(404)
                return
            rid = self.headers.get("X-Comparison-Request-ID")
            if not rid:
                self.send_error(400, "missing request ID")
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n < 1 or n > 1_000_000:
                    raise ValueError("invalid request length")
                body = json.loads(self.rfile.read(n))
                recorder.add(rid, "tr_http_body_complete")
                prompt = body["prompt"]
                count = int(body["max_new_tokens"])
                tokens = tuple(engine.tokenizer.encode(prompt, add_special_tokens=True))
                request = EngineRequest(rid, tokens, count,
                    eos_token_id=engine.stop_tokens.resolve(engine.tokenizer.eos_token_id))
                future = Future()
                sink = queue.SimpleQueue()
                future.add_done_callback(lambda _: sink.put(None))
                with engine._lock:
                    if engine._closing or engine._failure or engine.state != "ready":
                        raise RuntimeError("engine unavailable")
                    engine._queue.put([(request, future, sink, 0.0)])
                recorder.add(rid, "tq_tokenized_and_queued")
            except Exception as exc:
                data = json.dumps({"error": str(exc)}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                recorder.add(rid, "request_rejected")
                return
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while (generated := sink.get()) is not None:
                    data = json.dumps({"output_ids": list(generated)}).encode()
                    self.wfile.write(b"data: " + data + b"\n\n")
                    self.wfile.flush()
                    recorder.add(rid, "tw_sse_flush_returned", token_count=len(generated))
                future.result()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                recorder.add(rid, "http_done")
            except (BrokenPipeError, ConnectionResetError):
                recorder.add(rid, "client_disconnected")
            except Exception as exc:
                recorder.add(rid, "request_failed")
                try:
                    self.wfile.write(b"data: " +
                        json.dumps({"error": str(exc)}).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--mode", choices=("save", "load"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(
        args.model, world_size=4, mode=args.mode, archive=args.archive,
        max_batch=64, max_context=4096, block_size=16, num_blocks=4097,
        auto_kv_capacity=True, decode_fastpath=True, elastic_kv=True,
        device_memory_budget_mib=24576, operator_resources=True,
        shared_blas_workspace=True, weight_packing=True,
        prefill_decode_overlap=True, overlap_weight_loading=True,
        worker_prepare_overlap=True, prefill_graphs=True,
        prefill_tail_graphs=True, prefill_qkv_fusion=True,
        prefill_kv_only=True, coalesce_prefill=True, prefill_token_relay=True)
    engine = DistributedEngine(cfg, log_dir=args.output / "workers")
    engine.tokenizer.eos_token_id = None
    assert engine.num_blocks == 16385 and engine.memory_budget["kv_group_limit"] >= 240
    engine.scheduler.configure_budget(engine._kv_residency, 240)
    (args.output / "configuration.json").write_text(json.dumps({
        "contract": cfg.compatibility(), "num_blocks": engine.num_blocks,
        "kv_group_limit": engine.memory_budget["kv_group_limit"],
        "physical_kv_group_budget": 240}, indent=2))
    (args.output / "startup.json").write_text(json.dumps(engine.profile_report(), indent=2))
    recorder = Recorder()
    trace_engine(engine, recorder)
    server = Server(("127.0.0.1", args.port), handler_for(engine, recorder))
    try:
        print(f"Ember ready at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
        (args.output / "comparison-trace.json").write_text(
            json.dumps(recorder.snapshot()))
        (args.output / "final.json").write_text(json.dumps(engine.profile_report(), indent=2))


if __name__ == "__main__":
    main()
