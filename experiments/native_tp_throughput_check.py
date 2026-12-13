"""One native comparison plus fused-graph SAVE/LOAD correctness checks."""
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

import numpy as np
from experiments.compare_native_engines import PROMPTS, wave, stop


def compare(actual, expected, *, enforce=True):
    a, b = np.asarray(actual), np.asarray(expected)
    error = a - b
    result = {'nrmse': float(np.sqrt(np.mean(error**2)) / max(np.sqrt(np.mean(b**2)), 1e-6)),
              'max_absolute_error': float(np.max(np.abs(error))),
              'actual_argmax': int(a.argmax()), 'reference_argmax': int(b.argmax()),
              'reference_top2_margin': float(np.sort(b)[-1] - np.sort(b)[-2])}
    result['within_budget'] = bool(np.isfinite(a).all() and result['nrmse'] <= 0.02 and result['max_absolute_error'] <= 1.0)
    if enforce:
        assert result['within_budget'], result
    return result


def serve(args):
    from ember.cli import _make_handler
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode=args.mode,
        archive=str(args.archive), max_batch=getattr(args, 'max_batch', 4), max_context=64, num_blocks=32,
        decode_fastpath=getattr(args, 'decode_fastpath', False),
        decode_fusion=getattr(args, 'decode_fusion', False),
        borrow_reduce_output=getattr(args, 'borrow_reduce_output', False)),
        log_dir=args.output / 'workers')
    engine.tokenizer.eos_token_id = None
    (args.output / 'startup.json').write_text(json.dumps(engine.profile_report(), indent=2))
    class Handler(_make_handler(engine)):
        def do_GET(self):
            if self.path != '/validate':
                return super().do_GET()
            result = {'graphs': engine.validate_graphs()}
            tokens = engine.tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
            for name, size in [('teacher', 0)] + ([] if args.baseline_arm else [('chunk', 128), ('split', 16)]):
                replies = (engine.teacher_logits(tokens) if not size else
                           engine.teacher_logits(tokens, prefill_chunk_size=size))
                assert all(r['logits'] == replies[0]['logits'] for r in replies), 'rank logits differ'
                result[name] = replies[0]['logits']
            result['rank_logits_equal'] = True
            (args.output / 'diagnostics.json').write_text(json.dumps(result))
            body = json.dumps(result).encode()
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
    parser.add_argument('--port', type=int, default=31976)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--baseline-arm', action='store_true')
    parser.add_argument('--mode', default='native')
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--baseline-results', type=Path)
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
    summary = {'input_tokens': 25, 'output_tokens': 32, 'concurrency': 1, 'arms': [],
               'hostname': socket.gethostname(), 'measurement': 'same-host HTTP SSE perf_counter'}
    reference_logits = reference_tokens = candidate_tokens = None
    oracle = json.loads(args.oracle.read_text())['logits'] if args.oracle else None
    order = [('before', args.baseline, 'native'), ('after', candidate, 'native'),
             ('save-check', candidate, 'save'), ('load-check', candidate, 'load')]
    if args.baseline_results:
        baseline = json.loads((args.baseline_results / 'summary.json').read_text())['arms'][0]
        summary['arms'].append(baseline)
        summary['reused_baseline_results'] = str(args.baseline_results)
        reference_logits = json.loads((args.baseline_results / 'before/diagnostics.json').read_text())['teacher']
        reference_tokens = baseline['warmup']['requests'][0]['tokens']
        summary['baseline_vs_fp32'] = compare(reference_logits, oracle)
        order = order[1:]
    for label, source, mode in order:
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
                   '--port', str(args.port)] + (['--baseline-arm'] if label == 'before' else [])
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
                with urlopen(url + '/validate', timeout=120) as response:
                    checks = json.load(response)
                record['graphs'] = checks['graphs']
                if reference_logits is None:
                    reference_logits = checks['teacher']
                else:
                    record['fusion_vs_old'] = compare(checks['teacher'], reference_logits, enforce=oracle is None)
                    record['prefill_vs_old'] = compare(checks['chunk'], reference_logits, enforce=oracle is None)
                    record['split_vs_whole'] = compare(checks['split'], checks['chunk'])
                    if oracle is not None:
                        record['independent_fp32'] = {key: compare(checks[key], oracle)
                                                     for key in ('teacher', 'chunk', 'split')}
                record['warmup'] = wave(url, 'ember', prompt, 1, 32)
                tokens = record['warmup']['requests'][0]['tokens']
                if label == 'before':
                    reference_tokens = tokens
                elif label == 'after':
                    candidate_tokens = tokens
                else:
                    assert tokens == candidate_tokens, 'native/SAVE/LOAD tokens differ'
                record['tokens_equal_old'] = tokens == reference_tokens
                record['text'] = tokenizer.decode(tokens)
                if mode == 'native':
                    record['measurement'] = wave(url, 'ember', prompt, 1, 32)
                    assert record['measurement']['requests'][0]['tokens'] == tokens, 'repeat differs'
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
