"""Native OpenAI Completions facade over an existing Ember TP engine.

No proxy hop, engine patch or GPU import at module import time. The dedicated
benchmark process has one fixed EOS policy, set once before admitting traffic.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import hashlib
import json
import socket
import time
import uuid

from .protocol import parse_completion, response


class CompletionServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 256

    def __init__(self, address, engine, model, *, ignore_eos=False, token_records=None):
        self.engine, self.model, self.ignore_eos = engine, model, ignore_eos
        self.token_records = token_records
        self.eos_ids = set(engine.stop_tokens.resolve(engine.tokenizer.eos_token_id))
        if ignore_eos:
            # Existing Ember fixed-length benchmark contract. Never toggle this
            # per request: concurrent submissions share the tokenizer.
            engine.tokenizer.eos_token_id = None
            if engine.stop_tokens.resolve(None):
                raise ValueError('Engine does not support fixed-length EOS override')
        super().__init__(address, CompletionHandler)


class CompletionHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, code, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(code, {'error': {'message': message, 'type': 'invalid_request_error' if code == 400 else 'server_error'}})

    def do_GET(self):
        if self.path == '/health':
            ready = self.server.engine.state == 'ready' and not getattr(self.server.engine, '_failure', None)
            self.reply(200 if ready else 503, {'status': 'ready' if ready else 'unavailable'})
        elif self.path == '/v1/models':
            self.reply(200, {'object': 'list', 'data': [{'id': self.server.model, 'object': 'model',
                         'created': 0, 'owned_by': 'ember'}]})
        else:
            self.error(404, 'Unknown endpoint')

    def do_POST(self):
        if self.path != '/v1/completions':
            self.error(404, 'Unknown endpoint')
            return
        engine = self.server.engine
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 1_000_000:
                raise ValueError('Invalid request length')
            request = parse_completion(json.loads(self.rfile.read(size)), self.server.model, engine.config.max_context)
            if request.ignore_eos != self.server.ignore_eos:
                raise ValueError('ignore_eos must match the dedicated server EOS policy')
            prompt_token_ids = engine.tokenizer.encode(request.prompt, add_special_tokens=True)
            prompt_tokens = len(prompt_token_ids)
            if prompt_tokens + request.max_tokens > engine.config.max_context:
                raise ValueError('Request exceeds max_context')
            # The dedicated benchmark gateway and server share perf_counter_ns on h20.
            options = {}
            if 'X-Ember-Arrival-Ns' in self.headers:
                arrival = int(self.headers['X-Ember-Arrival-Ns'])
                if not 0 < arrival <= time.perf_counter_ns():
                    raise ValueError('Expected a past same-host request arrival')
                options['arrival_ns'] = arrival
            events = engine.generate_stream(request.prompt, request.max_tokens,
                                            prompt_token_ids=prompt_token_ids, **options)
        except (ValueError, TypeError) as exc:
            self.error(400, str(exc))
            return
        except Exception as exc:
            self.error(503, str(exc))
            return
        request_id, created = 'cmpl-' + uuid.uuid4().hex, int(time.time())
        emitted, tokens, connected = '', [], True
        token_times = [] if self.server.token_records is not None else None

        def chunk(text, reason=None, usage=None):
            if request.continuous_usage_stats and usage is None:
                usage = dict(prompt_tokens=prompt_tokens, completion_tokens=len(tokens),
                             total_tokens=prompt_tokens + len(tokens))
            obj = response(request_id, request.model, text, finish_reason=reason, usage=usage)
            obj['created'] = created
            return obj

        def send(obj):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write(b'data: ' + json.dumps(obj, ensure_ascii=False).encode() + b'\n\n')
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    connected = False

        if request.stream:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
        try:
            for tokens in events:
                if token_times is not None:
                    token_times.append(time.perf_counter_ns())
                # Byte-level tokens may end in an incomplete Unicode character.
                # Do not publish replacement characters that will later change.
                text = engine.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                stable = text.rstrip('\ufffd')
                if not stable.startswith(emitted):
                    raise RuntimeError('Tokenizer rewrote already published text')
                if request.stream and len(stable) > len(emitted):
                    send(chunk(stable[len(emitted):]))
                emitted = stable
            text = engine.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if token_times is not None:
                self.server.token_records.append(dict(
                    prompt_sha256=hashlib.sha256(request.prompt.encode()).hexdigest(),
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    token_ids=tokens, perf_ns=token_times))
            reason = 'stop' if not request.ignore_eos and tokens and tokens[-1] in self.server.eos_ids else 'length'
            usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': len(tokens),
                     'total_tokens': prompt_tokens + len(tokens)}
            if request.stream:
                if len(text) > len(emitted): send(chunk(text[len(emitted):]))
                send(chunk('', reason))
                if request.include_usage:
                    obj = chunk('', usage=usage)
                    obj['choices'] = []
                    send(obj)
                if connected:
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
            else:
                self.reply(200, chunk(text, reason, usage))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if request.stream: send({'error': {'message': str(exc), 'type': 'server_error'}})
            else: self.error(500, str(exc))
        finally:
            # Ember currently has no cancellation API. Drain this bounded request
            # on disconnect/error so its queue and request ownership are released.
            for _ in events:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='JSON with the qualified ParallelConfig fields; mode must be load')
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--port', type=int, default=32280)
    parser.add_argument('--ignore-eos', action='store_true')
    parser.add_argument('--allocation-id', required=True)
    parser.add_argument('--gpus', type=int, nargs=4, default=[4,5,6,7])
    parser.add_argument('--evidence-dir', help='New directory for LOAD correctness evidence')
    parser.add_argument('--record-tokens', action='store_true',
                        help='Record each engine token at the HTTP handler before text decoding')
    parser.add_argument('--profile', action='store_true', help='Collect coordinator scheduling and request timings')
    parser.add_argument('--measure-residency', action='store_true', help='Record KV before and after idle trim')
    args = parser.parse_args()
    from pathlib import Path
    import os
    import signal
    from .core import ROOT, read
    from .core import write
    from .runner import verify_lease
    if (ROOT != Path('/home/kanascale/Ember').resolve() or args.gpus not in ([0,1,2,3], [4,5,6,7])
            or os.environ.get('CUDA_VISIBLE_DEVICES') != ','.join(map(str, args.gpus))):
        parser.error('Use canonical h20 checkout and CUDA_VISIBLE_DEVICES matching the TP4 GPU group')
    config = read(args.config)
    if config.get('mode') != 'load' or config.get('world_size') != 4:
        parser.error('This entry point requires a qualified TP4 LOAD configuration')
    verify_lease(args.allocation_id, args.gpus)
    evidence = Path(args.evidence_dir) if args.evidence_dir else None
    if args.record_tokens and not evidence:
        parser.error('--record-tokens requires --evidence-dir')
    if args.measure_residency and not evidence:
        parser.error('--measure-residency requires --evidence-dir')
    token_records = [] if args.record_tokens else None
    if evidence:
        evidence.mkdir(parents=True, exist_ok=False)
        write(evidence/'tp-config.json', config)
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    engine = DistributedEngine(ParallelConfig(**config), profile=args.profile)
    try:
        if evidence:
            write(evidence/'startup.json', engine.profile_report())
        with CompletionServer(('127.0.0.1', args.port), engine, args.model_name,
                              ignore_eos=args.ignore_eos, token_records=token_records) as server:
            print(json.dumps({'ready': True, 'port': args.port, 'model': args.model_name}), flush=True)
            server.serve_forever()
    finally:
        try:
            if args.measure_residency:
                write(evidence/'residency.json', dict(before=engine.kv_memory(), after=engine.trim_kv_cache()))
        finally:
            engine.close()
        if evidence:
            write(evidence/'final.json', engine.profile_report())
            if token_records is not None:
                write(evidence/'tokens.json', token_records)
    # The external job owner holds and releases the allocation after the server exits.


if __name__ == '__main__':
    main()
