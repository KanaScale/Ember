"""One h20 startup and 32-token HTTP measurement for each requested runtime."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import re
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path('/home/kanascale/Ember')
GPUS = ('0', '1', '2', '3')
LEASE = 'r_5f0b304513544594b01e8b2e44daaef7'
PORT = 32391
MODEL = '/home/kanascale/models/Qwen3-32B'
EMBER_CONFIG = ROOT / 'experiments/runs/runtime-tokenizer-overlap-20261210/candidate-load/config.json'
SG_COMMAND = ROOT / 'experiments/runs/runtime-rank-packed-three-way-20261210/sglang-retry/command.json'
VLLM_COMMAND = ROOT / 'experiments/runs/fixed-memory-matrix-20261209/b32/long_c64/vllm/command.json'
FOUNDRY_PYTHON = '/data/nvme2/kanascale/envs/sglang-foundry-upstream-3e966530/bin/python'
FOUNDRY_SOURCE = Path('/data/nvme2/kanascale/vendor/sglang-upstream-3e966530')
FOUNDRY_SHA = '3e966530a8fdbe60585f36e6898be27d94546b28'
ARMS = ('ember', 'sglang', 'vllm', 'sglang_foundry')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_memory():
    rows = subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {row.split(',')[0].strip(): int(row.split(',')[1]) for row in rows.splitlines()}


def allocation(*, empty=True):
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
    lease = next(x for x in state['my_allocations'] if x['id'] == LEASE)
    now = __import__('datetime').datetime.fromisoformat(state['now'])
    end = __import__('datetime').datetime.fromisoformat(lease['end'])
    assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == set(GPUS)
    assert (end - now).total_seconds() > 600
    assert state['monitor']['fresh'] and not state['monitor']['error']
    if empty:
        assert not any(state['monitor']['processes'][g] for g in GPUS), state['monitor']['processes']
    return state


def wait_empty(seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
        if state['monitor']['fresh'] and not any(state['monitor']['processes'][g] for g in GPUS):
            return
        time.sleep(2)
    raise RuntimeError('GPU processes remain after server shutdown')


def wait_ready(process, url, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited before Ready: {process.returncode}')
        try:
            with urlopen(url + '/health', timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.1)
    raise TimeoutError('server did not become Ready')


def request(url, model, prompt, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=60)
    body = {'model': model, 'prompt': prompt, 'max_tokens': 32,
            'temperature': 0, 'ignore_eos': True, 'stream': False}
    began = time.perf_counter_ns()
    req = Request(url + '/v1/completions', data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    done = time.perf_counter_ns()
    tokens = result['usage']['completion_tokens']
    assert tokens == 32, (tokens, result)
    return {'sent_ns': began, 'done_ns': done, 'seconds': (done - began) / 1e9,
            'tokens': tokens, 'text': result['choices'][0]['text'],
            'finish_reason': result['choices'][0]['finish_reason']}


def four_requests(url, model, prompts):
    barrier = threading.Barrier(5)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(request, url, model, prompt, barrier) for prompt in prompts]
        barrier.wait(timeout=60)
        rows = [future.result() for future in futures]
    elapsed = (max(row['done_ns'] for row in rows) - min(row['sent_ns'] for row in rows)) / 1e9
    return {'requests': rows, 'makespan_seconds': elapsed,
            'tokens_per_second': sum(row['tokens'] for row in rows) / elapsed}


def command_and_env(arm, output, foundry_config=None, foundry_mode='load'):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(GPUS), OMP_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if arm == 'ember':
        python = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
        runtime = ROOT / 'experiments/runs/restore-native-pipeline-20261204/runtime-v4'
        env.update(PYTHONPATH=f'{ROOT}:{runtime}',
                   LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
                   EMBER_BLAS_WORKSPACE_LIBRARY=str(ROOT / 'experiments/runs/blas-workspace-20261206/native-v2/ember_blas_workspace.so'),
                   EMBER_NONFUSED_INIT_PLAN='1', EMBER_PREFILL_INIT_PLAN='1',
                   EMBER_TOKENIZER_OVERLAP='1')
        command = [python, '-m', 'benchmarks.ember_server', '--config', str(EMBER_CONFIG),
                   '--model-name', 'Qwen3-32B', '--port', str(PORT), '--ignore-eos',
                   '--allocation-id', LEASE, '--gpus', *GPUS,
                   '--evidence-dir', str(output / 'evidence')]
        cwd = ROOT
    elif arm in ('sglang', 'vllm', 'sglang_foundry'):
        original = SG_COMMAND if arm != 'vllm' else VLLM_COMMAND
        command = list(json.loads(original.read_text())['argv'])
        command[command.index('--port') + 1] = str(PORT)
        if arm != 'vllm':
            command += ['--disable-flashinfer-autotune',
                        '--cuda-graph-backend-prefill', 'disabled',
                        '--disable-cuda-graph-padding',
                        '--disable-custom-all-reduce', '--enable-torch-symm-mem',
                        '--skip-server-warmup']
            env.update(TORCHDYNAMO_DISABLE='1', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
                       NVSHMEM_DISABLE_NCCL='1', NCCL_IB_DISABLE='1',
                       NVSHMEM_REMOTE_TRANSPORT='none',
                       PYTORCH_CUDA_ALLOC_CONF='pinned_use_cuda_host_register:True,pinned_num_register_threads:8')
        if arm == 'sglang_foundry':
            command[0] = FOUNDRY_PYTHON
            command += ['--cuda-graph-persistence', foundry_mode,
                        '--cuda-graph-persistence-config', str(foundry_config)]
            env['PYTHONPATH'] = str(FOUNDRY_SOURCE / 'python')
            if foundry_mode == 'load':
                env['FOUNDRY_MMAP_ARCHIVE'] = '1'
        cwd = ROOT
    return command, env, cwd


def run_arm(arm, output, first_prompt, prompts, foundry_config=None):
    allocation()
    output.mkdir()
    command, env, cwd = command_and_env(arm, output, foundry_config)
    write(output / 'command.json', {'argv': command, 'cwd': str(cwd),
          'env': {k: env.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH',
                'EMBER_NONFUSED_INIT_PLAN', 'EMBER_PREFILL_INIT_PLAN',
                'EMBER_TOKENIZER_OVERLAP', 'EMBER_PACKED_WEIGHTS')},
          'source_command': str({'sglang': SG_COMMAND, 'vllm': VLLM_COMMAND,
                                 'sglang_foundry': SG_COMMAND}.get(arm, EMBER_CONFIG))})
    process = None
    summary = {'arm': arm, 'passed': False}
    try:
        with (output / 'run.log').open('w') as log:
            began = time.perf_counter()
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            wait_ready(process, url)
            summary['startup_seconds'] = time.perf_counter() - began
            summary['ready_memory_mib'] = gpu_memory()
            with urlopen(url + '/v1/models', timeout=10) as response:
                model = json.load(response)['data'][0]['id']
            summary['served_model'] = model
            summary['first'] = request(url, model, first_prompt)
            summary['four'] = four_requests(url, model, prompts)
            summary['after_memory_mib'] = gpu_memory()
            if arm == 'ember':
                record = json.loads((output / 'evidence/startup.json').read_text())
                ranks = record['execution']['rank_startup']
                assert all(x['capture_calls'] == x['cuda_capture_calls'] == 0 for x in ranks)
                summary['load_capture_calls'] = [x['capture_calls'] for x in ranks]
            elif arm == 'sglang_foundry':
                log.flush()
                restored = [int(x) for x in re.findall(r'\[Foundry\] Loaded (\d+) SGLang graphs',
                    (output / 'run.log').read_text(errors='replace'))]
                assert len(restored) == 4 and all(x > 0 for x in restored), restored
                summary['restored_rank_graphs'] = restored
            summary['passed'] = True
            write(output / 'summary.json', summary)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        write(output / 'process_cleanup.json', {'pid': process.pid if process else None,
              'returncode': process.returncode if process else None})
        wait_empty()
    return summary


def prepare_foundry(output, foundry_config):
    allocation()
    output.mkdir()
    command, env, cwd = command_and_env('sglang_foundry', output,
        foundry_config, foundry_mode='save')
    write(output / 'command.json', {'argv': command, 'cwd': str(cwd)})
    process = None
    try:
        with (output / 'run.log').open('w') as log:
            began = time.perf_counter()
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            wait_ready(process, f'http://127.0.0.1:{PORT}')
            write(output / 'summary.json', {'save_ready_seconds': time.perf_counter() - began,
                'ready_memory_mib': gpu_memory()})
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        wait_empty()


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not output.exists()
    allocation()
    output.mkdir(parents=True)
    files = [ROOT / p for p in ('ember/distributed/engine.py', 'ember/distributed/worker.py',
             'experiments/runtime_four_startup_metrics.py')]
    files += [EMBER_CONFIG, SG_COMMAND, VLLM_COMMAND,
              FOUNDRY_SOURCE / 'python/sglang/srt/utils/foundry_adapter.py',
              ROOT / 'experiments/runs/runtime-rank-packed-three-way-20261210/ember/baseline-archive/complete.json']
    hashes = {str(p): sha(p) for p in files}
    write(output / 'identity.json', {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
          'status': subprocess.check_output(['git', 'status', '--short'], text=True),
          'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
          'hashes': hashes, 'gpus': GPUS, 'lease': LEASE,
          'versions': {'sglang': '1.0.0', 'vllm': '0.35.0',
                       'sglang_foundry': f'upstream main {FOUNDRY_SHA}',
                       'foundry_core': '0.1.0'}})
    foundry_config = output / 'foundry.toml'
    foundry_config.write_text('base_addr = 0x600000000000\nregion_size = "256GB"\n'
        f'workspace_root = "{output / "foundry_archive"}"\n')
    prepare_foundry(output / 'foundry_save', foundry_config)
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    write(output / 'fixture.json', {'first_prompt': first_prompt, 'four_prompts': prompts,
          'output_tokens': 32, 'model': MODEL, 'endpoint': '/v1/completions',
          'request': {'temperature': 0, 'ignore_eos': True, 'stream': False}})
    rows = {}
    for arm in ARMS:
        rows[arm] = run_arm(arm, output / arm, first_prompt, prompts, foundry_config)
        print(json.dumps({'arm': arm, 'startup_seconds': rows[arm]['startup_seconds'],
                          'first_request_seconds': rows[arm]['first']['seconds'],
                          'four_tokens_per_second': rows[arm]['four']['tokens_per_second'],
                          'ready_memory_mib': rows[arm]['ready_memory_mib']}), flush=True)
        assert hashes == {str(p): sha(p) for p in files}
    comparison = {'passed': all(x['passed'] for x in rows.values()),
                  'startup_seconds': {k: v['startup_seconds'] for k, v in rows.items()},
                  'first_request_seconds': {k: v['first']['seconds'] for k, v in rows.items()},
                  'four_tokens_per_second': {k: v['four']['tokens_per_second'] for k, v in rows.items()},
                  'ready_memory_mib': {k: v['ready_memory_mib'] for k, v in rows.items()},
                  'first_text_equal': len({v['first']['text'] for v in rows.values()}) == 1,
                  'four_text_equal': all(len({rows[k]['four']['requests'][i]['text'] for k in rows}) == 1
                                         for i in range(4))}
    write(output / 'comparison.json', comparison)
    write(output / 'cleanup.json', {'reservation_preserved': LEASE,
          'gpu_processes': subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
              '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()})


if __name__ == '__main__':
    main(Path(sys.argv[1]))
