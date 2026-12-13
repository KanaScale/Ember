"""One server-side Qwen3-30B-A3B EP4 comparison on H20 GPU4-7."""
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

import pynvml


ROOT = Path('/home/kanascale/Ember')
MODEL = Path('/home/kanascale/models/Qwen3-30B-A3B')
ARCHIVE = ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused'
GPUS = ('4', '5', '6', '7')
LEASE = 'r_697bf31f9c644058a7b7947c531306c4'
PORT = 32463
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
SG_PYTHON = '/data/nvme2/kanascale/envs/sglang-upstream-1.0.0/bin/python'
VLLM_PYTHON = '/data/nvme2/kanascale/envs/vllm-upstream-0.35.0/bin/python'
PROMPTS = (
    'What is expert parallelism in one sentence?',
    'Describe CUDA Graph replay in one sentence.',
    'Why shard MoE experts across GPUs?',
    'What does a model router select?',
)
FIRST_PROMPT = 'Explain CUDA Graph persistence for inference in one sentence.'
SOURCES = (
    'ember/cli.py', 'ember/models/adapter.py', 'ember/models/qwen3_moe.py',
    'ember/models/expert_parallel.py', 'ember/models/dense_tp.py',
    'ember/distributed/config.py', 'ember/distributed/collective.py', 'ember/distributed/worker.py',
    'ember/execution/execution_plan.py', 'ember/graphs/graph_manager.py',
    'experiments/runtime_ep_three_framework_comparison.py',
)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity():
    foundry = Path(PYTHON).parents[1] / 'lib/python3.12/site-packages/foundry'
    return {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT)).hexdigest(),
        'sources': {name: digest(ROOT / name) for name in SOURCES},
        'runtime': {name: digest(foundry / name) for name in
                    ('libcuda_hook.so', 'ops.cpython-312-x86_64-linux-gnu.so')},
        'archive_complete_sha256': digest(ARCHIVE / 'complete.json'),
        'model_config_sha256': digest(MODEL / 'config.json'),
        'model_manifest_sha256': digest(MODEL / 'model.sha256'),
        'model_revision': 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39',
        'gpus': GPUS, 'lease': LEASE,
        'sglang_version': '1.0.0', 'vllm_version': '0.35.0',
    }


def allocation(empty=True):
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
    now = datetime.fromisoformat(state['now'])
    lease = next(x for x in state['my_allocations'] if x['id'] == LEASE)
    assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == set(GPUS)
    assert (datetime.fromisoformat(lease['end']) - now).total_seconds() > 600
    assert state['monitor']['fresh'] and not state['monitor']['error']
    if empty:
        assert not any(state['monitor']['processes'][g] for g in GPUS), state['monitor']['processes']
    return state['now']


def wait_empty():
    for _ in range(90):
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
        if state['monitor']['fresh'] and all(not state['monitor']['processes'][g] for g in GPUS):
            return
        time.sleep(1)
    raise RuntimeError('GPU processes remain after shutdown')


def gpu_memory():
    rows = subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {gpu.strip(): int(mib.strip()) for gpu, mib in
            (row.split(',') for row in rows.splitlines())}


def environment(arm):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(GPUS), OMP_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if arm == 'ember':
        env.update(
            PYTHONPATH=f'{ROOT}:{ROOT}/experiments/runs/restore-native-pipeline-20261204/runtime-v4',
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
            EMBER_TOKENIZER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
            EMBER_MODEL_META_PREWARM='1', EMBER_PACKED_WEIGHTS='0',
            EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
            EMBER_NONFUSED_INIT_PLAN='1', EMBER_WEIGHT_TRANSFER_OVERLAP='1',
            EMBER_EP_EAGER_PREFILL='1')
    return env


def command(arm, output):
    if arm == 'ember':
        return [PYTHON, '-m', 'ember.cli', '--model', str(MODEL), '--mode', 'load',
                '--archive', str(ARCHIVE), '--tp-size', '1', '--ep-size', '4',
                '--max-batch', '4', '--max-context', '4096', '--block-size', '16',
                '--num-blocks', '1025', '--prefill-chunk-size', '128',
                '--dtype', 'bfloat16', '--attention', 'flashinfer',
                '--worker-timeout', '1200', '--worker-log-dir', str(output / 'workers'),
                '--profile', '--overlap-weight-loading', '--ep-fused-moe',
                '--port', str(PORT)]
    if arm == 'sglang':
        return [SG_PYTHON, '-m', 'sglang.launch_server', '--model-path', str(MODEL),
                '--served-model-name', 'Qwen3-30B-A3B', '--tp-size', '4',
                '--ep-size', '4', '--attn-dp-size', '4', '--dtype', 'bfloat16',
                '--context-length', '4096', '--max-running-requests', '4',
                '--max-total-tokens', '16384', '--mem-fraction-static', '0.4',
                '--page-size', '16', '--chunked-prefill-size', '128',
                '--attention-backend', 'flashinfer', '--cuda-graph-max-bs-decode', '4',
                '--disable-radix-cache', '--host', '127.0.0.1', '--port', str(PORT)]
    if arm == 'vllm':
        return [VLLM_PYTHON, '-m', 'vllm.entrypoints.openai.api_server',
                '--model', str(MODEL), '--served-model-name', 'Qwen3-30B-A3B',
                '--tensor-parallel-size', '1', '--data-parallel-size', '4',
                '--enable-expert-parallel', '--enable-ep-weight-filter',
                '--dtype', 'bfloat16', '--max-model-len', '4096', '--max-num-seqs', '4',
                '--max-num-batched-tokens', '2048', '--gpu-memory-utilization', '0.4',
                '--host', '127.0.0.1', '--port', str(PORT), '--seed', '0']
    raise ValueError(arm)


def wait_ready(process, url):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited before Ready: {process.returncode}')
        try:
            with urlopen(url + '/health', timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(.1)
    raise TimeoutError('server did not become Ready')


def request(arm, url, prompt, count, barrier=None):
    if barrier:
        barrier.wait(timeout=60)
    if arm == 'ember':
        endpoint = '/generate'
        body = {'prompt': prompt, 'max_new_tokens': count}
    else:
        endpoint = '/v1/completions'
        body = {'model': 'Qwen3-30B-A3B', 'prompt': prompt, 'max_tokens': count,
                'temperature': 0, 'ignore_eos': True, 'stream': False}
    began = time.perf_counter_ns()
    with urlopen(Request(url + endpoint, data=json.dumps(body).encode(),
                         headers={'Content-Type': 'application/json'}), timeout=600) as response:
        result = json.load(response)
    done = time.perf_counter_ns()
    if arm == 'ember':
        tokens = len(result['token_ids'])
        output = result['token_ids']
    else:
        tokens = result['usage']['completion_tokens']
        output = result['choices'][0]['text']
    assert tokens == count, (arm, tokens, result)
    return {'start_ns': began, 'end_ns': done, 'seconds': (done - began) / 1e9,
            'tokens': tokens, 'output': output}


def run_arm(arm, output):
    allocated_at = allocation()
    output.mkdir()
    cmd, env = command(arm, output), environment(arm)
    write(output / 'command.json', {'argv': cmd, 'cwd': str(ROOT), 'allocated_at': allocated_at,
          'environment': {k: v for k, v in env.items() if k.startswith('EMBER_') or
                          k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH')}})
    process = None
    result = {'arm': arm, 'passed': False}
    try:
        with (output / 'run.log').open('w') as log:
            began = time.perf_counter_ns()
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            wait_ready(process, url)
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - began) / 1e9
            result['ready_memory_mib'] = gpu_memory()
            if arm == 'ember':
                with urlopen(url + '/profile', timeout=10) as response:
                    profile = json.load(response)
                write(output / 'profile.json', profile)
                result['capture_calls'] = [rank['capture_calls'] for rank in
                                           profile['execution']['rank_startup']]
                assert result['capture_calls'] == [0, 0, 0, 0]
            pynvml.nvmlInit()
            handles = {g: pynvml.nvmlDeviceGetHandleByIndex(int(g)) for g in GPUS}
            samples = []
            stop = threading.Event()
            def sample():
                while not stop.is_set():
                    samples.append({g: pynvml.nvmlDeviceGetMemoryInfo(h).used // 1048576
                                    for g, h in handles.items()})
                    stop.wait(.05)
            monitor = threading.Thread(target=sample, daemon=True)
            monitor.start()
            try:
                result['first_16'] = request(arm, url, FIRST_PROMPT, 16)
                barrier = threading.Barrier(5)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(request, arm, url, prompt, 128, barrier)
                               for prompt in PROMPTS]
                    barrier.wait(timeout=60)
                    rows = [future.result() for future in futures]
                elapsed = (max(row['end_ns'] for row in rows) -
                           min(row['start_ns'] for row in rows)) / 1e9
                result['four_128'] = {'seconds': elapsed, 'tokens': sum(x['tokens'] for x in rows),
                                      'tokens_per_second': sum(x['tokens'] for x in rows) / elapsed,
                                      'requests': rows}
            finally:
                stop.set()
                monitor.join()
                pynvml.nvmlShutdown()
            result['peak_request_memory_mib'] = {g: max(x[g] for x in samples) for g in GPUS}
            result['memory_samples'] = len(samples)
            result['after_memory_mib'] = gpu_memory()
            if arm == 'ember':
                with urlopen(url + '/profile', timeout=10) as response:
                    write(output / 'profile_after.json', json.load(response))
            result['passed'] = True
            write(output / 'summary.json', result)
            print(json.dumps({'arm': arm, 'ready_s': result['popen_to_ready_seconds'],
                'first_16_s': result['first_16']['seconds'],
                'four_128_tok_s': result['four_128']['tokens_per_second'],
                'ready_memory_mib': result['ready_memory_mib'],
                'peak_request_mib': result['peak_request_memory_mib']}), flush=True)
    except BaseException as exc:
        result['error'] = repr(exc)
        write(output / 'summary.json', result)
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write(output / 'cleanup.json', {'pid': process.pid if process else None,
              'returncode': process.returncode if process else None})
        wait_empty()
    return result


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not output.exists()
    assert len(list(MODEL.glob('model-*-of-*.safetensors'))) == 16
    assert (ARCHIVE / 'complete.json').is_file()
    allocation()
    output.mkdir(parents=True)
    before = identity()
    write(output / 'identity_before.json', before)
    write(output / 'fixture.json', {'model': str(MODEL), 'prompts': PROMPTS,
          'first_prompt': FIRST_PROMPT, 'first_tokens': 16, 'output_tokens_each': 128,
          'parallel_requests': 4, 'memory_sample_period_seconds': .05})
    for arm in ('ember', 'sglang', 'vllm'):
        run_arm(arm, output / arm)
        after = identity()
        assert after == before, (arm, 'source identity changed during experiment')
    write(output / 'identity_after.json', identity())
    write(output / 'comparison.json', {arm: json.loads((output / arm / 'summary.json').read_text())
                                            for arm in ('ember', 'sglang', 'vllm')})


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run_arm(sys.argv[2], Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
