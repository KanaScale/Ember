"""HTTP lifecycle, routing and native generation endpoints."""
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .http import send, stream_items, wait_result
from .metrics import Metrics, RequestRecord
from .openai import model_info, respond
from .stream import Observation, StreamBuffer


def make_handler(engine):
    metrics = Metrics()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/metrics':
                return send(self,200,metrics.render(),'text/plain; version=0.0.4; charset=utf-8')
            if self.path == '/v1/models' and (hasattr(engine,'submit_generation') or hasattr(engine,'endpoint')):
                if hasattr(engine,'request_engine'):
                    with engine.request_engine(optional=True,route_key=self.headers.get('X-Ember-Route-Key')) as current:
                        if current is None:
                            return self.send_error(503, 'no healthy generation')
                        return send(self,200,dict(object='list',data=[model_info(current)]))
                return send(self,200,dict(object='list',data=[model_info(engine)]))
            if self.path == "/health":
                if getattr(engine, "state", "ready") != "ready" or getattr(engine, "_failure", None):
                    self.send_error(503, "engine is unavailable")
                    return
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
            if self.path not in ('/generate','/generate_stream','/v1/completions','/v1/chat/completions',
                                 '/v1/embeddings','/v1/rerank'):
                return self.send_error(404)
            self.record = RequestRecord(metrics,self.path)
            try:
                return self._route()
            except (ConnectionError,TimeoutError) as exc:
                self.record.fail(exc)
            except Exception as exc:
                self.record.fail(exc)
                raise
            finally:
                metrics.finish(self.record)

        def _route(self):
            if hasattr(engine,'request_engine'):
                with engine.request_engine(optional=True,route_key=self.headers.get('X-Ember-Route-Key')) as current:
                    if current is None:
                        self.record.outcome='unavailable'
                        return self.send_error(503, 'no healthy generation')
                    return self._dispatch_post(current)
            return self._dispatch_post(engine)

        def _dispatch_post(self, engine):
            record = self.record
            record.bind(engine)
            if hasattr(engine, 'endpoint'):
                from .tasks import respond_task
                return respond_task(self, engine)
            if self.path in ('/v1/chat/completions','/v1/completions') and hasattr(engine,'submit_generation'):
                return respond(self,engine,metrics)
            if self.path not in ("/generate", "/generate_stream"):
                record.outcome = 'error'
                return self.send_error(404)
            streaming = self.path == "/generate_stream"
            sink = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > (16_000_000 if getattr(engine, '_vision', None) else 1_000_000):
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(length))
                prompt = payload["prompt"]
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                count = int(payload.get("max_new_tokens", 32))
                opts = {k:payload[k] for k in ('timeout_ms','priority','adapter','cache_salt') if k in payload}
                if 'adapter' in opts and ('images' in payload or not hasattr(engine,'submit_generation')):
                    raise ValueError('per-request adapters require the distributed text engine')
                if 'sampling' in payload:
                    if streaming or 'images' in payload or not isinstance(payload['sampling'],dict):
                        raise ValueError('use /generate with a text prompt and sampling object')
                    if {'sink','draft_model','cache_salt'} & payload['sampling'].keys() or opts.keys() & payload['sampling'].keys():
                        raise ValueError('invalid or duplicate sampling controls')
                    opts.update(payload['sampling'])
                if 'images' in payload:
                    record.task = 'vision'
                    import base64
                    if not isinstance(payload['images'], list) or not payload['images']:
                        raise ValueError('expected a non-empty list of base64 images')
                    images = [base64.b64decode(v, validate=True) for v in payload['images']]
                if 'images' in payload or hasattr(engine,'submit_generation'):
                    sink = Observation(metrics,record.started,StreamBuffer(metrics) if streaming else None,record)
                    future = (engine.submit_images(prompt,images,count,sink=sink,**opts) if 'images' in payload
                              else engine.submit_generation(prompt,count,sink=sink,**opts))
                    if streaming:
                        from ember.scheduling.generation import TokenStream
                        events = TokenStream(future,sink)
                    else:
                        future.add_done_callback(sink.done)
                        result = wait_result(self,future)
                elif opts or 'sampling' in payload:
                    raise ValueError('request controls require the worker runtime')
                elif streaming:
                    events = engine.generate_stream(prompt, count)
                else:
                    result = engine.generate(prompt, count)
                status = 200
            except ConnectionError as exc:
                record.fail(exc)
                return
            except Exception as exc:
                record.fail(exc)
                status = (504 if isinstance(exc,TimeoutError) else 429 if isinstance(exc,BlockingIOError)
                          else 400 if isinstance(exc,(ValueError,KeyError,TypeError)) else 500)
                result = {"error":str(exc)}
            if streaming and status == 200:
                try:
                    self.connection.settimeout(5.)
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    stream = stream_items(self, events.read) if hasattr(events, 'read') else events
                    for token_ids in stream:
                        record.output = len(token_ids)
                        data = json.dumps({"output_ids": token_ids}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except ConnectionError as exc:
                    record.fail(exc)
                except Exception as exc:
                    record.fail(exc)
                    try:
                        data = json.dumps({"error": str(exc)}).encode()
                        self.wfile.write(b"data: " + data + b"\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    events.close()
                    if sink is not None:
                        sink.queue.discard()
                return
            if status==200:
                record.output=len(result.get('token_ids',()))
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(engine, host: str, port: int) -> None:
    class InferenceHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128

    server = InferenceHTTPServer((host, port), make_handler(engine))
    try:
        print(f"Ember ready at http://{host}:{port}", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
