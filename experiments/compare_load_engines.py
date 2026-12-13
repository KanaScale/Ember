"""Prepare matching SGLang archive, then one LOAD measurement per engine."""
import argparse
import hashlib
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--serve-ember', action='store_true')
    parser.add_argument('--mode')
    parser.add_argument('--archive')
    parser.add_argument('--port', type=int, default=31977)
    args = parser.parse_args()
    if args.serve_ember:
        from ember.cli import _serve
        from ember.distributed.config import ParallelConfig
        from ember.distributed.engine import DistributedEngine
        engine = DistributedEngine(ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4,
            mode=args.mode, archive=args.archive, max_batch=64, max_context=64, num_blocks=32),
            log_dir=args.output / 'workers')
        engine.tokenizer.eos_token_id = None
        (args.output / 'startup.json').write_text(json.dumps(engine.profile_report(), indent=2))
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        _serve(engine, '127.0.0.1', args.port)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = '/home/kanascale/models/Qwen3-32B'
    sg = Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python')
    sg_runtime = Path('/home/kanascale/ember-baselines/overlays/sglang-tp4-pull')
    helpers = Path('/home/kanascale/Ember/experiments/runs/compact-load-20261203')
    ember = Path('/home/kanascale/Ember/experiments/runs/native-throughput-20261204/source-qualified')
    ember_runtime = Path('/home/kanascale/ember-baselines/overlays/foundry-8ebf121')
    ember_archive = root / 'ember-archive'
    config = root / 'foundry.toml'
    config.write_text(f'base_addr = 0x600000000000\nregion_size = "256GB"\nworkspace_root = "{root / "sglang-archive"}"\n')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert len(tokenizer.encode(PROMPTS['long'], add_special_tokens=True)) == 25
    provenance = {'sglang_commit': subprocess.check_output(['git', '-C', str(sg.parent), 'rev-parse', 'HEAD'], text=True).strip(),
                  'files': {}}
    for folder in (sg / 'sglang', sg_runtime / 'foundry', ember_runtime / 'foundry', ember / 'ember'):
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.so'):
                provenance['files'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    summary = {'hostname': socket.gethostname(), 'input_tokens': 25, 'output_tokens': 32,
               'concurrency': 1, 'max_batch': 64, 'max_context': 64, 'buckets': [1, 2, 4, 8, 16, 32, 64], 'arms': []}
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    sg_tokens = None
    ember_tokens = None
    for kind, mode in [('sglang', 'save'), ('ember', 'save'), ('sglang', 'load'), ('ember', 'load')]:
        directory = root / f'{kind}-{mode}'
        directory.mkdir()
        env = {k:v for k,v in os.environ.items() if not k.startswith('EMBER_') and k not in ('LD_PRELOAD','FOUNDRY_MODE')}
        env.update(OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1', SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
                   SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0', TORCHDYNAMO_DISABLE='1', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
                   NVSHMEM_DISABLE_NCCL='1', NCCL_IB_DISABLE='1', NVSHMEM_REMOTE_TRANSPORT='none')
        port = 31977
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', port))
        if kind == 'sglang':
            env['PYTHONPATH'] = ':'.join(map(str, (sg, sg_runtime, helpers)))
            env['EMBER_FOUNDRY_CUSTOM_AR_PROBE'] = '1'
            env['EMBER_FOUNDRY_TP4_PULL_' + ('OBSERVE' if mode == 'save' else 'RESTORE')] = '1'
            command = [sys.executable, '-m', 'sglang.launch_server', '--model-path', model, '--tp-size', '4',
                '--host', '127.0.0.1', '--port', str(port), '--dtype', 'bfloat16', '--context-length', '64',
                '--max-running-requests', '64', '--max-total-tokens', '512', '--mem-fraction-static', '0.6',
                '--disable-radix-cache', '--attention-backend', 'flashinfer', '--cuda-graph-backend-decode', 'full',
                '--cuda-graph-backend-prefill', 'disabled', '--cuda-graph-max-bs-decode', '64',
                '--cuda-graph-bs-decode', '1', '2', '4', '8', '16', '32', '64', '--enforce-disable-flashinfer-allreduce-fusion',
                '--cuda-graph-persistence', mode, '--cuda-graph-persistence-config', str(config),
                '--stream-interval', '1', '--random-seed', '0']
            cwd = sg.parent
        else:
            env['PYTHONPATH'] = ':'.join(map(str, (ember, ember_runtime)))
            command = [sys.executable, str(Path(__file__).resolve()), '--serve-ember',
                       '--archive', str(ember_archive), '--mode', mode,
                       '--output', str(directory), '--port', str(port)]
            cwd = ember
        record = {'engine': kind, 'mode': mode, 'command': command,
                  'environment': {k:v for k,v in env.items() if k.startswith('EMBER_') or k == 'PYTHONPATH'}}
        summary['arms'].append(record)
        process = None
        try:
            with (directory / 'server.log').open('w') as log:
                start = time.perf_counter()
                process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                url = f'http://127.0.0.1:{port}'
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'{kind} {mode} exited before health')
                    try:
                        with urlopen(url + '/health', timeout=1) as response:
                            if response.status == 200:
                                break
                    except Exception:
                        pass
                    if time.perf_counter() - start > 240:
                        raise TimeoutError(f'{kind} {mode} readiness')
                    time.sleep(0.05)
                record['startup_seconds'] = time.perf_counter() - start
                record['warmup'] = wave(url, kind, PROMPTS['long'], 1, 32)
                tokens = record['warmup']['requests'][0]['tokens']
                if kind == 'sglang' and mode == 'save':
                    sg_tokens = tokens
                elif kind == 'sglang':
                    assert tokens == sg_tokens, 'SGLang SAVE/LOAD output differs'
                elif mode == 'save':
                    ember_tokens = tokens
                else:
                    assert tokens == ember_tokens, 'Ember SAVE/LOAD output differs'
                if mode == 'load':
                    record['measurement'] = wave(url, kind, PROMPTS['long'], 1, 32)
                    assert record['measurement']['requests'][0]['tokens'] == tokens
                    if kind == 'sglang':
                        log_text = (directory / 'server.log').read_text(errors='replace')
                        assert 'mode=load' in log_text and '[Ember TP4 LOAD guard]' in log_text
                        assert 'Loaded 7 SGLang graphs' in log_text
                        assert 'cuda-graph persistence disabled, continuing natively' not in log_text
                    else:
                        startup = json.loads((directory / 'startup.json').read_text())
                        assert all(r['cuda_capture_calls'] == 0 for r in startup['execution']['rank_startup'])
                record['tokens_equal_sglang'] = tokens == sg_tokens
                record['text'] = tokenizer.decode(tokens)
                record['passed'] = True
                print(f'{kind} {mode}: startup={record["startup_seconds"]:.3f}s', flush=True)
        finally:
            if process is not None:
                stop(process)
            (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    summary['passed'] = True
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
