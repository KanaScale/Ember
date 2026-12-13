"""One server-side Qwen3-30B-A3B pure EP4 SAVE/LOAD acceptance run."""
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
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path('/home/kanascale/Ember')
MODEL = Path('/home/kanascale/models/Qwen3-30B-A3B')
OUT = ROOT / 'experiments/runs/ep-cute-cache-qwen3-30b-a3b-20261211'
ARCHIVE = OUT / 'archive-ep4-cute-cache'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
GPU_IDS = ('4', '5', '6', '7')
PORT = 32447
PROMPT = 'Explain CUDA Graph persistence for inference in one sentence.'
FOUR_PROMPTS = (
    'What is expert parallelism in one sentence?',
    'Describe CUDA Graph replay in one sentence.',
    'Why shard MoE experts across GPUs?',
    'What does a model router select?',
)
SOURCE_PATHS = (
    'ember/cli.py', 'ember/models/adapter.py', 'ember/models/qwen3_moe.py',
    'ember/models/expert_parallel.py', 'ember/models/dense_tp.py',
    'ember/distributed/config.py', 'ember/distributed/collective.py', 'ember/distributed/worker.py',
    'ember/execution/execution_plan.py', 'ember/graphs/graph_manager.py',
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def shell(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity():
    foundry = Path(PYTHON).parents[1] / 'lib/python3.12/site-packages/foundry'
    return {
        'commit': shell('git', 'rev-parse', 'HEAD'),
        'status': shell('git', 'status', '--short'),
        'diff_sha256': hashlib.sha256(subprocess.check_output(
            ['git', 'diff', '--binary', 'HEAD'], cwd=ROOT)).hexdigest(),
        'sources': {name: digest(ROOT / name) for name in SOURCE_PATHS},
        'runtime': {name: digest(foundry / name) for name in
                    ('libcuda_hook.so', 'ops.cpython-312-x86_64-linux-gnu.so')},
        'harness': digest(ROOT / 'experiments/runtime_real_ep_acceptance.py'),
        'model_config': digest(MODEL / 'config.json'),
        'model_index': digest(MODEL / 'model.safetensors.index.json'),
        'model_manifest': digest(MODEL / 'model.sha256'),
        'model_revision': 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39',
    }


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPU_IDS]))
    now = datetime.fromisoformat(state['now'])
    leases = [entry for entry in state['my_allocations'] if
              entry['state'] == 'active' and
              set(GPU_IDS) <= set(entry['active_gpu_ids']) and
              datetime.fromisoformat(entry['start']) <= now and
              (datetime.fromisoformat(entry['end']) - now).total_seconds() > 120]
    if not leases or not state['monitor']['fresh'] or state['monitor']['error'] or any(
            state['monitor']['processes'][gpu] for gpu in GPU_IDS):
        raise RuntimeError('GPU4-7 are not allocated and clear for the EP run')
    return leases[0]['id'], state['now']


def wait_for_allocation():
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        try:
            lease = allocation()
            print(f'GPU allocation ready: {lease}', flush=True)
            return
        except RuntimeError:
            time.sleep(15)
    raise TimeoutError('GPU4-7 did not become allocated and clear within two hours')


def memory():
    output = subprocess.check_output(['nvidia-smi', '--id='+','.join(GPU_IDS),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {gpu.strip(): int(mib.strip()) for gpu, mib in
            (line.split(',') for line in output.splitlines())}


def environment():
    value = {key: item for key, item in os.environ.items()
             if not key.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_')) and
             key not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    value.update(CUDA_VISIBLE_DEVICES=','.join(GPU_IDS), OMP_NUM_THREADS='1',
        PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTHONPATH=f'{ROOT}:{ROOT}/experiments/runs/restore-native-pipeline-20261204/runtime-v4',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
        EMBER_TOKENIZER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
        EMBER_MODEL_META_PREWARM='1', EMBER_PACKED_WEIGHTS='0',
        EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
        EMBER_NONFUSED_INIT_PLAN='1', EMBER_WEIGHT_TRANSFER_OVERLAP='1',
        CUTE_DSL_CACHE_DIR='/data/nvme2/kanascale/cache/cute-dsl-ep')
    return value


def command(mode, log_dir):
    return [PYTHON, '-m', 'ember.cli', '--model', str(MODEL), '--mode', mode,
        '--archive', str(ARCHIVE), '--tp-size', '1', '--ep-size', '4',
        '--max-batch', '4', '--max-context', '4096', '--block-size', '16',
        '--num-blocks', '1025', '--prefill-chunk-size', '128',
        '--dtype', 'bfloat16', '--attention', 'flashinfer',
        '--worker-timeout', '1200', '--worker-log-dir', str(log_dir),
        '--profile', '--overlap-weight-loading', '--ep-fused-moe', '--port', str(PORT)]


def request(url, prompt, count):
    body = json.dumps({'prompt': prompt, 'max_new_tokens': count}).encode()
    started = time.perf_counter_ns()
    with urlopen(Request(url + '/generate', data=body,
                         headers={'Content-Type': 'application/json'}), timeout=600) as response:
        answer = json.load(response)
    return {'answer': answer, 'elapsed_seconds': (time.perf_counter_ns() - started) / 1e9}


def wait_clean():
    for _ in range(45):
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPU_IDS]))
        if state['monitor']['fresh'] and all(not state['monitor']['processes'][gpu]
                                            for gpu in GPU_IDS):
            return
        time.sleep(1)
    raise RuntimeError('EP workers remain after shutdown')


def run(mode):
    lease, allocated_at = allocation()
    target = OUT / mode
    target.mkdir(parents=True, exist_ok=False)
    argv = command(mode, target / 'workers')
    env = environment()
    write(target / 'command.json', {'argv': argv, 'lease': lease,
        'allocated_at': allocated_at, 'environment': {key: item for key, item in env.items()
        if key.startswith(('EMBER_', 'CUTE_DSL_')) or key in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH')}})
    process = None
    result = {'mode': mode, 'passed': False}
    try:
        with (target / 'run.log').open('w') as log:
            began = time.perf_counter_ns()
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Ember {mode} exited {process.returncode}')
                try:
                    with urlopen(url + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError(f'Ember {mode} did not become Ready')
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - began) / 1e9
            result['ready_memory_mib'] = memory()
            with urlopen(url + '/profile', timeout=10) as response:
                profile = json.load(response)
            write(target / 'profile.json', profile)
            result['capture_calls'] = [rank.get('capture_calls') for rank in
                profile['execution']['rank_startup']]
            result['first'] = request(url, PROMPT, 4 if mode == 'save' else 16)
            if mode == 'load':
                barrier = threading.Barrier(5)
                def one(prompt):
                    barrier.wait(timeout=30)
                    return request(url, prompt, 16)
                started = time.perf_counter_ns()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    jobs = [pool.submit(one, prompt) for prompt in FOUR_PROMPTS]
                    barrier.wait(timeout=30)
                    rows = [job.result() for job in jobs]
                result['four_elapsed_seconds'] = (time.perf_counter_ns() - started) / 1e9
                result['four'] = rows
                with urlopen(url + '/stats', timeout=10) as response:
                    write(target / 'stats.json', json.load(response))
                saved_path = OUT / 'save/summary.json'
                if saved_path.is_file():
                    saved = json.loads(saved_path.read_text())['first']['answer']['token_ids']
                    assert result['first']['answer']['token_ids'][:len(saved)] == saved
                assert result['capture_calls'] == [0, 0, 0, 0]
                assert all(row['answer']['token_ids'] for row in rows)
            result['passed'] = True
            write(target / 'summary.json', result)
            print(json.dumps({key: value for key, value in result.items()
                if key not in ('first', 'four')}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        result['error'] = repr(exc)
        write(target / 'summary.json', result)
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write(target / 'cleanup.json', {'pid': process.pid if process else None,
            'returncode': process.returncode if process else None})
        wait_clean()


def main():
    modes = list(sys.argv[1:])
    if '--wait' in modes:
        modes.remove('--wait')
        print('Waiting for the allocated GPU4-7 window', flush=True)
        wait_for_allocation()
    OUT.mkdir(parents=True, exist_ok=True)
    if len(list(MODEL.glob('model-*-of-*.safetensors'))) != 16:
        raise RuntimeError('official Qwen3-30B-A3B weights are incomplete')
    write(OUT / 'identity_before.json', identity())
    for mode in (tuple(modes) or ('save', 'load')):
        run(mode)
    write(OUT / 'identity_after.json', identity())
    if (ARCHIVE / 'complete.json').is_file():
        (OUT / 'archive_sha256.txt').write_text(digest(ARCHIVE / 'complete.json') + '\n')


if __name__ == '__main__':
    main()
