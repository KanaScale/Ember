"""One baseline/candidate comparison, 25 input tokens, concurrency 1 only."""
from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from experiments.compare_native_engines import PROMPTS, wave, stop


def serve(args):
    from ember.cli import _make_handler
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode=args.mode,
        archive=str(args.archive), max_batch=4, max_context=64, num_blocks=32),
        log_dir=args.output / 'workers')
    engine.tokenizer.eos_token_id = None
    (args.output / 'startup.json').write_text(json.dumps(engine.profile_report(), indent=2))
    class Handler(_make_handler(engine)):
        def do_GET(self):
            if self.path != '/validate':
                return super().do_GET()
            body = json.dumps(engine.validate_graphs()).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        (args.output / 'final.json').write_text(json.dumps(engine.profile_report(), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--port', type=int, default=31975)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--mode', default='native')
    args = parser.parse_args()
    if args.serve:
        return serve(args)
    args.output.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = PROMPTS['long']
    assert len(tokenizer.encode(prompt, add_special_tokens=True)) == 25
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    candidate = Path(__file__).resolve().parents[1]
    summary = {'input_tokens': 25, 'output_tokens': 32, 'concurrency': 1,
               'hostname': socket.gethostname(), 'arms': [],
               'timing': 'same-host loopback HTTP SSE, perf_counter; Popen to health; no cache flush'}
    reference = None
    for label, source, mode in [('before', args.baseline, 'native'),
                                ('after', candidate, 'native'),
                                ('save-check', candidate, 'save'),
                                ('load-check', candidate, 'load')]:
        directory = args.output / label
        directory.mkdir()
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', args.port))
        env = os.environ.copy()
        for key in list(env):
            if key.startswith('EMBER_') or key in ('LD_PRELOAD', 'FOUNDRY_MODE'):
                env.pop(key)
        env['PYTHONPATH'] = str(source) + os.pathsep + env.get('PYTHONPATH', '')
        env.update(OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
        command = [sys.executable, str(Path(__file__).resolve()), '--serve', '--model', args.model,
                   '--mode', mode, '--archive', str(args.archive), '--output', str(directory),
                   '--port', str(args.port)]
        record = {'label': label, 'source': str(source), 'mode': mode, 'command': command}
        summary['arms'].append(record)
        process = None
        try:
            with (directory / 'server.log').open('w') as log:
                started = time.perf_counter()
                process = subprocess.Popen(command, env=env, cwd=source, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                url = f'http://127.0.0.1:{args.port}'
                deadline = time.monotonic() + 300
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'{label} exited before ready')
                    try:
                        with urlopen(url + '/health', timeout=1) as response:
                            if response.status == 200:
                                break
                    except Exception:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError(label)
                    time.sleep(0.05)
                record['startup_seconds'] = time.perf_counter() - started
                # Correctness checks are outside startup and serving measurements.
                with urlopen(url + '/validate', timeout=90) as response:
                    record['graphs'] = json.load(response)
                record['warmup'] = wave(url, 'ember', prompt, 1, 32)
                tokens = record['warmup']['requests'][0]['tokens']
                if reference is None:
                    reference = tokens
                assert tokens == reference, f'{label}: token mismatch'
                if mode == 'native':
                    record['measurement'] = wave(url, 'ember', prompt, 1, 32)
                    assert record['measurement']['requests'][0]['tokens'] == reference
                if mode == 'load':
                    startup = json.loads((directory / 'startup.json').read_text())
                    assert all(r['cuda_capture_calls'] == 0 for r in startup['execution']['rank_startup'])
                record['passed'] = True
                print(f'{label}: startup={record["startup_seconds"]:.3f}s; checks passed', flush=True)
        finally:
            if process is not None:
                stop(process)
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    summary['passed'] = True
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
