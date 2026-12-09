"""Experiment-only ASGI request/SSE timestamps for the frozen SGLang install."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time


if os.environ.get("COMPARISON_V2_TRACE") == "1":
    _lock = threading.Lock()
    _events = {}

    def _add(request_id, phase, token_count=None):
        with _lock:
            _events.setdefault(request_id, []).append({
                "phase": phase, "time_ns": time.monotonic_ns(),
                "token_count": token_count})

    class TraceMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)
            if scope["path"] == "/comparison_trace":
                with _lock:
                    body = json.dumps(_events).encode()
                await send({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
            rid = next((value.decode() for key, value in scope["headers"]
                        if key == b"x-comparison-request-id"), None)
            if rid is None:
                return await self.app(scope, receive, send)

            async def traced_receive():
                message = await receive()
                if (message["type"] == "http.request"
                        and not message.get("more_body", False)):
                    _add(rid, "tr_http_body_complete")
                return message

            async def traced_send(message):
                counts = []
                if message["type"] == "http.response.body":
                    for line in message.get("body", b"").splitlines():
                        if not line.startswith(b"data: "):
                            continue
                        data = line[6:].strip()
                        if data == b"[DONE]":
                            _add(rid, "http_done_body_ready")
                            continue
                        try:
                            item = json.loads(data)
                            if "output_ids" in item:
                                counts.append(len(item["output_ids"]))
                        except (ValueError, TypeError):
                            pass
                    for count in counts:
                        _add(rid, "tk_http_sse_body_ready", count)
                await send(message)
                for count in counts:
                    _add(rid, "tw_asgi_send_returned", count)

            return await self.app(scope, traced_receive, traced_send)

    class Loader(importlib.abc.Loader):
        def __init__(self, actual):
            self.actual = actual

        def create_module(self, spec):
            if hasattr(self.actual, "create_module"):
                return self.actual.create_module(spec)
            return None

        def exec_module(self, module):
            self.actual.exec_module(module)
            module.app.add_middleware(TraceMiddleware)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "sglang.srt.entrypoints.http_server":
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, Finder())
