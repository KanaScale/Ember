"""One LOAD comparison against the unmodified, wheel-verified Foundry baseline.

Prepare root/sglang-original from git archive and root/stock-runtime from the
original wheel before invoking. No Ember code is put on the SGLang server path.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from urllib.request import urlopen

from experiments.compare_native_engines import PROMPTS, wave, stop
from experiments.native_tp_decode_check import wait_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--serve-ember', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--port', type=int, default=31977)
    args = parser.parse_args()
    args.model = '/home/kanascale/models/Qwen3-32B'
    if args.serve_ember:
        from experiments.native_tp_throughput_check import serve
        args.max_batch, args.baseline_arm = 64, False
        args.decode_fastpath = args.decode_fusion = True
        return serve(args)

    root = args.root.resolve()
    output = root / 'results'
    output.mkdir()
    sg = root / 'sglang-original/python'
    stock = root / 'stock-runtime'
    ember = Path('/home/kanascale/Ember/experiments/runs/restore-resources-20261204/source-optin')
    ember_runtime = Path('/home/kanascale/ember-baselines/overlays/foundry-8ebf121')
    reference = Path('/home/kanascale/Ember/experiments/runs/decode-bottlenecks-20261204/results')
    expected_logits = json.loads((reference / 'candidate-load/diagnostics.json').read_text())
    original = json.loads((reference / 'summary.json').read_text())
    expected_ember = next(a for a in original['arms'] if a['label'] == 'candidate-load')['warmup']['requests'][0]['tokens']
    config = root / 'foundry.toml'
    config.write_text(f'base_addr = 0x600000000000\nregion_size = "256GB"\nworkspace_root = "{root / "sglang-archive"}"\n')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    assert len(tokenizer.encode(PROMPTS['long'], add_special_tokens=True)) == 25
    summary = {'hostname': socket.gethostname(), 'input_tokens': 25, 'output_tokens': 32,
               'concurrency': 1, 'buckets': [1, 2, 4, 8, 16, 32, 64],
               'measurement': 'h20 localhost perf_counter Popen->health and SSE; one warmup/one measured request',
               'sglang_baseline': 'original Foundry wheel; clean fixed SGLang commit; no Ember adaptations',
               'ember': {'source': str(ember), 'runtime': str(ember_runtime),
                         'decode_fastpath': True, 'decode_fusion': True},
               'arms': []}
    sources = {}
    for folder in (ember/'ember', ember_runtime/'foundry'):
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix in ('.py', '.so', '.cuh'):
                sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root/'ember-identity.json').write_text(json.dumps(sources, indent=2))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    saved_tokens = {}
    for kind, mode in [('sglang', 'save'), ('ember', 'save'), ('sglang', 'load'), ('ember', 'load')]:
        directory = output / f'{kind}-{mode}'
        directory.mkdir()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_')) and k not in ('LD_PRELOAD', 'PYTHONPATH')}
        env.update(OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                   SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0', SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0',
                   TORCHDYNAMO_DISABLE='1', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
                   NVSHMEM_DISABLE_NCCL='1', NCCL_IB_DISABLE='1', NVSHMEM_REMOTE_TRANSPORT='none')
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', args.port))
        if kind == 'sglang':
            env['PYTHONPATH'] = f'{sg}:{stock}'
            command = [sys.executable, '-m', 'sglang.launch_server', '--model-path', args.model,
                       '--tp-size', '4', '--host', '127.0.0.1', '--port', str(args.port),
                       '--dtype', 'bfloat16', '--context-length', '64', '--max-running-requests', '64',
                       '--max-total-tokens', '512', '--mem-fraction-static', '0.6', '--disable-radix-cache',
                       '--attention-backend', 'flashinfer', '--cuda-graph-backend-decode', 'full',
                       '--cuda-graph-backend-prefill', 'disabled', '--cuda-graph-max-bs-decode', '64',
                       '--cuda-graph-bs-decode', '1', '2', '4', '8', '16', '32', '64',
                       '--enforce-disable-flashinfer-allreduce-fusion', '--cuda-graph-persistence', mode,
                       '--cuda-graph-persistence-config', str(config), '--stream-interval', '1', '--random-seed', '0']
            cwd = root/'sglang-original'
        else:
            env['PYTHONPATH'] = f'{ember}:{ember_runtime}'
            command = [sys.executable, str(Path(__file__).resolve()), '--root', str(root), '--serve-ember',
                       '--mode', mode, '--archive', str(root/'ember-archive'), '--output', str(directory),
                       '--port', str(args.port)]
            cwd = ember
        record = {'engine': kind, 'mode': mode, 'command': command, 'cwd': str(cwd),
                  'environment': {k: v for k, v in env.items() if k in ('PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES')
                                  or k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))}}
        summary['arms'].append(record)
        process = None
        try:
            with (directory/'server.log').open('w') as log:
                import time
                start = time.perf_counter()
                process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                url = f'http://127.0.0.1:{args.port}'
                record['startup_seconds'] = wait_ready(process, url, start)
                if kind == 'ember':
                    with urlopen(url+'/validate', timeout=180) as response:
                        checks = json.load(response)
                    for key in ('teacher', 'chunk', 'split'):
                        assert checks[key] == expected_logits[key], f'{mode} {key} changed'
                    record['graphs'] = checks['graphs']
                    record['logits_exact_historical'] = True
                else:
                    text = (directory/'server.log').read_text()
                    assert "'disable_custom_all_reduce': True" in text
                    assert "'enable_torch_symm_mem': True" in text
                    assert '[Ember TP4' not in text and 'continuing natively' not in text
                    if mode == 'load':
                        assert text.count('Loaded 7 SGLang graphs') == 4
                    record['original_symm_pins_confirmed'] = True
                record['warmup'] = wave(url, kind, PROMPTS['long'], 1, 32)
                tokens = record['warmup']['requests'][0]['tokens']
                if mode == 'save':
                    saved_tokens[kind] = tokens
                else:
                    assert tokens == saved_tokens[kind], f'{kind} SAVE/LOAD output differs'
                if kind == 'ember':
                    assert tokens == expected_ember
                    if mode == 'load':
                        startup = json.loads((directory/'startup.json').read_text())
                        assert all(r['cuda_capture_calls'] == 0 for r in startup['execution']['rank_startup'])
                if mode == 'load':
                    record['measurement'] = wave(url, kind, PROMPTS['long'], 1, 32)
                    assert record['measurement']['requests'][0]['tokens'] == tokens
                record['tokens_equal_sglang'] = tokens == saved_tokens['sglang']
                record['text'] = tokenizer.decode(tokens)
                record['passed'] = True
                print(f'{kind} {mode}: startup={record["startup_seconds"]:.3f}s passed', flush=True)
        finally:
            if process is not None:
                stop(process)
            (output/'summary.json').write_text(json.dumps(summary, indent=2))
    summary['passed'] = True
    (output/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
