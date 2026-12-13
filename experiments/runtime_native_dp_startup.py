"""Server-side native DP SAVE/LOAD startup and request verification."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/runtime-native-dp4-gpu0-20261210-accepted'
MODEL = '/home/kanascale/models/Qwen3-32B'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
GPU_IDS = ('0', '1', '2', '3')
LEASE = 'r_171bbbe20dc94d8ab0f453b9438592e5'
DP_SIZE = 4
PORT = 32412
PROMPT = 'Explain CUDA Graph persistence for inference startup in one sentence.'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def scheduler():
    return json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPU_IDS]))


def allocation():
    state = scheduler()
    now = datetime.fromisoformat(state['now'])
    leases = [item for item in state['my_allocations'] if item['id'] == LEASE and
              item['state'] == 'active' and set(GPU_IDS) <= set(item['active_gpu_ids']) and
              (datetime.fromisoformat(item['end']) - now).total_seconds() > 600]
    assert leases, 'No valid GPU0-3 reservation with at least ten minutes remaining'
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not state['monitor']['processes'][gpu] for gpu in GPU_IDS)
    return state['now']


def wait_clean():
    for _ in range(30):
        state = scheduler()
        if (state['monitor']['fresh'] and not state['monitor']['error'] and
                all(not state['monitor']['processes'][gpu] for gpu in GPU_IDS)):
            return
        time.sleep(1)
    raise RuntimeError('GPU worker process remained after server shutdown')


def env():
    result = {k: v for k, v in os.environ.items()
              if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_')) and
              k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    result.update(CUDA_VISIBLE_DEVICES=','.join(GPU_IDS), OMP_NUM_THREADS='1',
        PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTHONPATH=f'{ROOT}:{ROOT}/experiments/runs/restore-native-pipeline-20261204/runtime-v4',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
        EMBER_NONFUSED_INIT_PLAN='1', EMBER_PREFILL_INIT_PLAN='1',
        EMBER_TOKENIZER_OVERLAP='1', EMBER_WORKER_CPU_THREADS='4',
        EMBER_WEIGHT_CPU_THREADS='8', EMBER_WEIGHT_TRANSFER_OVERLAP='1',
        EMBER_EARLY_CUDA_INIT='1', EMBER_MODEL_META_PREWARM='1',
        EMBER_EXACT_CUTE_NORM='1', EMBER_PACKED_WEIGHTS='0')
    return result


def command(mode):
    return [PYTHON, '-m', 'ember.cli', '--model', MODEL, '--mode', mode,
        '--archive', str(OUT / 'dp4_archive'), '--dp-size', str(DP_SIZE), '--tp-size', '1',
        '--max-batch', '4', '--max-context', '4096', '--block-size', '16',
        '--num-blocks', '1025', '--dtype', 'bfloat16', '--attention', 'flashinfer',
        '--decode-fastpath', '--overlap-weight-loading', '--prefill-chunk-size', '128',
        '--region-size', '128GB', '--worker-timeout', '600', '--port', str(PORT),
        '--operator-resources', '--prefill-decode-overlap', '--worker-prepare-overlap',
        '--prefill-graphs', '--prefill-tail-graphs', '--prefill-qkv-fusion',
        '--prefill-kv-only', '--coalesce-prefill', '--prefill-token-relay', '--mixed-forward']


def memory():
    output = subprocess.check_output(['nvidia-smi', '--id='+','.join(GPU_IDS),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {gpu.strip(): int(mib.strip()) for gpu, mib in
            (row.split(',') for row in output.splitlines())}


def request(url, prompt, count):
    body = json.dumps({'prompt': prompt, 'max_new_tokens': count}).encode()
    data = Request(url + '/generate', data=body,
                   headers={'Content-Type': 'application/json'})
    try:
        with urlopen(data, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode()}') from exc


def run(mode):
    allocated_at = allocation()
    target = OUT / mode
    target.mkdir(parents=True, exist_ok=False)
    argv, environment = command(mode), env()
    write(target / 'command.json', {'argv': argv, 'cwd': str(ROOT), 'lease': LEASE,
        'allocated_at': allocated_at, 'env': {key: value for key, value in environment.items()
        if key.startswith('EMBER_') or key in ('CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH')}})
    process = None
    result = {'mode': mode, 'passed': False}
    try:
        with (target / 'run.log').open('w') as log:
            began = time.perf_counter_ns()
            process = subprocess.Popen(argv, cwd=ROOT, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'DP {mode} exited {process.returncode}')
                try:
                    with urlopen(url + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError(f'DP {mode} did not become Ready')
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - began) / 1e9
            result['ready_memory_mib'] = memory()
            with urlopen(url + '/profile', timeout=10) as response:
                profile = json.load(response)
            write(target / 'profile.json', profile)
            result['load_capture_calls'] = ([replica['execution']['rank_startup'][0]['capture_calls']
                for replica in profile['replicas']] if mode == 'load' else None)
            result['replica_startup_seconds'] = [replica['startup_seconds']
                for replica in profile['replicas']]
            if mode == 'load':
                result['first'] = request(url, PROMPT, 16)
                fixture = json.loads((ROOT / 'experiments/runs/runtime-four-metrics-official-20261210/fixture.json').read_text())
                prompts = fixture['four_prompts']
                barrier = threading.Barrier(5)
                def one(prompt):
                    barrier.wait(timeout=30)
                    return request(url, prompt, 32)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    jobs = [pool.submit(one, prompt) for prompt in prompts]
                    barrier.wait(timeout=30)
                    rows = [job.result() for job in jobs]
                expected = json.loads((ROOT / 'experiments/runs/runtime-four-metrics-official-20261210/ember/summary.json').read_text())
                result['four_equal_reference'] = [row['text'] == reference['text'] for row, reference in
                    zip(rows, expected['four']['requests'])]
                result['four_token_counts'] = [len(row['token_ids']) for row in rows]
                with urlopen(url + '/stats', timeout=10) as response:
                    stats = json.load(response)
                write(target / 'stats.json', stats)
                result['planned_batch_sizes'] = [replica['planned_batch_sizes'] for replica in stats['replicas']]
                assert result['load_capture_calls'] == [0] * DP_SIZE
                assert result['four_equal_reference'] == [True] * 4
                assert result['four_token_counts'] == [32] * 4
            result['passed'] = True
            write(target / 'summary.json', result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        result['error'] = repr(exc)
        write(target / 'summary.json', result)
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write(target / 'cleanup.json', {'pid': process.pid if process else None,
            'returncode': process.returncode if process else None})
        wait_clean()


def identity():
    paths = ['ember/distributed/dp_engine.py', 'ember/distributed/engine.py', 'ember/cli.py',
             'ember/distributed/config.py', 'ember/graphs/prefill_graphs.py']
    return {'commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'status': subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
            'diff_sha256': subprocess.check_output(['bash','-lc','git diff | sha256sum'],cwd=ROOT,text=True).split()[0],
            'source_sha256': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / 'identity_before.json', identity())
    modes = tuple(sys.argv[1:]) or ('save','load')
    for mode in modes:
        run(mode)
    write(OUT / 'identity_after.json', identity())
    if 'save' in modes:
        archive = OUT / 'dp4_archive' / 'complete.json'
        (OUT / 'archive_sha256.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest() + '\n')


if __name__ == '__main__':
    main()
