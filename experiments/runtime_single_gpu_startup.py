"""Single-GPU Qwen3-32B startup comparison; timing runs on h20."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/runtime-single-gpu-startup-20261210'
MODEL = '/home/kanascale/models/Qwen3-32B'
GPU = '0'
PORT = 32411
LEASES = {'r_290e9b0996604babaf0c69b75679336e',
          'r_64215b4d1bd241e0a8ea6d853cc26f9f'}
EMBER_PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
SG_PYTHON = '/data/nvme2/kanascale/envs/sglang-upstream-1.0.0/bin/python'
VLLM_PYTHON = '/data/nvme2/kanascale/envs/vllm-upstream-0.35.0/bin/python'
FOUNDRY_PYTHON = '/data/nvme2/kanascale/envs/sglang-foundry-upstream-3e966530/bin/python'
FOUNDRY_SOURCE = '/data/nvme2/kanascale/vendor/sglang-upstream-3e966530/python'
PROMPT = 'Explain CUDA Graph persistence for inference startup in one sentence.'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', GPU]))
    from datetime import datetime
    now = datetime.fromisoformat(state['now'])
    leases = [x for x in state['my_allocations'] if x['id'] in LEASES and
              x['state'] == 'active' and GPU in x['active_gpu_ids'] and
              (datetime.fromisoformat(x['end']) - now).total_seconds() > 600]
    assert leases, 'No valid GPU0 allocation with time remaining'
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not state['monitor']['processes'][GPU], state['monitor']['processes'][GPU]
    return leases[0]['id']


def memory():
    output = subprocess.check_output(['nvidia-smi', '-i', GPU,
        '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    return int(output.strip())


def env_for(arm, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    env.update(CUDA_VISIBLE_DEVICES=GPU, OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if arm in ('ember', 'ember_modern'):
        env.update(PYTHONPATH=f'{ROOT}:{ROOT}/experiments/runs/restore-native-pipeline-20261204/runtime-v4',
                   LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib')
        if arm == 'ember_modern':
            env.update(EMBER_NONFUSED_INIT_PLAN='1', EMBER_TOKENIZER_OVERLAP='1',
                       EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
                       EMBER_WEIGHT_TRANSFER_OVERLAP='1')
    elif arm in ('sglang', 'foundry'):
        env.update(TORCHDYNAMO_DISABLE='1', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
                   PYTORCH_CUDA_ALLOC_CONF='pinned_use_cuda_host_register:True,pinned_num_register_threads:8')
        if arm == 'foundry':
            env['PYTHONPATH'] = FOUNDRY_SOURCE
            if mode == 'load':
                env['FOUNDRY_MMAP_ARCHIVE'] = '1'
    return env


def command_for(arm, mode):
    if arm == 'ember_modern':
        return [EMBER_PYTHON, '-m', 'ember.cli', '--model', MODEL, '--mode', mode,
                '--archive', str(OUT / 'ember_modern_archive'), '--tp-size', '1',
                '--max-batch', '4', '--max-context', '4096', '--block-size', '16',
                '--num-blocks', '1025', '--dtype', 'bfloat16', '--attention', 'flashinfer',
                '--decode-fastpath', '--overlap-weight-loading', '--prefill-chunk-size', '128',
                '--region-size', '128GB', '--worker-timeout', '600', '--port', str(PORT)]
    if arm == 'ember':
        return [EMBER_PYTHON, '-m', 'ember.cli', '--model', MODEL, '--mode', mode,
                '--archive', str(OUT / 'ember_archive'), '--tp-size', '1',
                '--legacy-single-engine',
                '--max-batch', '4', '--max-context', '4096', '--block-size', '16',
                '--num-blocks', '1025', '--dtype', 'bfloat16', '--attention', 'flashinfer',
                '--prefill-chunk-size', '128', '--chunk-attention', 'flashinfer',
                '--region-size', '128GB', '--port', str(PORT)]
    if arm in ('sglang', 'foundry'):
        argv = [FOUNDRY_PYTHON if arm == 'foundry' else SG_PYTHON,
                '-m', 'sglang.launch_server', '--model-path', MODEL,
                '--tp-size', '1', '--host', '127.0.0.1', '--port', str(PORT),
                '--dtype', 'bfloat16', '--context-length', '4096',
                '--max-running-requests', '4', '--max-total-tokens', '16384',
                '--mem-fraction-static', '0.85', '--page-size', '16',
                '--chunked-prefill-size', '2048', '--attention-backend', 'flashinfer',
                '--cuda-graph-backend-decode', 'full', '--cuda-graph-backend-prefill', 'disabled',
                '--cuda-graph-max-bs-decode', '4', '--cuda-graph-bs-decode', '1', '2', '4',
                '--stream-interval', '1', '--random-seed', '0',
                '--served-model-name', 'Qwen3-32B', '--disable-flashinfer-autotune',
                '--disable-cuda-graph-padding', '--skip-server-warmup']
        if arm == 'foundry':
            argv += ['--cuda-graph-persistence', mode,
                     '--cuda-graph-persistence-config', str(OUT / 'foundry.toml')]
        return argv
    return [VLLM_PYTHON, '-m', 'vllm.entrypoints.openai.api_server',
            '--model', MODEL, '--served-model-name', 'Qwen3-32B',
            '--tensor-parallel-size', '1', '--dtype', 'bfloat16',
            '--max-model-len', '4096', '--max-num-seqs', '4',
            '--max-num-batched-tokens', '2048', '--gpu-memory-utilization', '0.85',
            '--host', '127.0.0.1', '--port', str(PORT), '--seed', '0']


def run(arm, mode):
    lease = allocation()
    name = f'{arm}_{mode}' if mode == 'save' else arm
    target = OUT / name
    target.mkdir(parents=True, exist_ok=False)
    argv = command_for(arm, mode)
    env = env_for(arm, mode)
    write(target / 'command.json', {'argv': argv, 'cwd': str(ROOT),
          'env': {key: env.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH',
                  'LD_LIBRARY_PATH', 'FOUNDRY_MMAP_ARCHIVE')}, 'lease': lease})
    process = None
    result = {'arm': arm, 'mode': mode, 'passed': False}
    try:
        with (target / 'run.log').open('w') as log:
            began = time.perf_counter_ns()
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{arm}/{mode} exited {process.returncode}')
                try:
                    with urlopen(url + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError(f'{arm}/{mode} not Ready')
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - began) / 1e9
            result['ready_memory_mib'] = memory()
            if mode == 'load' or arm in ('sglang', 'vllm'):
                body = ({'prompt': PROMPT, 'max_new_tokens': 16} if arm.startswith('ember') else
                        {'model': 'Qwen3-32B', 'prompt': PROMPT, 'max_tokens': 16,
                         'temperature': 0, 'stream': False})
                endpoint = '/generate' if arm.startswith('ember') else '/v1/completions'
                request = Request(url + endpoint, data=json.dumps(body).encode(),
                                  headers={'Content-Type': 'application/json'})
                with urlopen(request, timeout=180) as response:
                    smoke = json.load(response)
                result['smoke'] = {'text': smoke.get('text') if arm.startswith('ember') else
                                            smoke['choices'][0]['text'],
                                   'tokens': len(smoke.get('token_ids', [])) if arm.startswith('ember') else
                                             smoke.get('usage', {}).get('completion_tokens')}
            if arm == 'ember_modern':
                with urlopen(url + '/profile', timeout=10) as response:
                    profile = json.load(response)
                write(target / 'profile.json', profile)
                result['load_capture_calls'] = [rank['capture_calls'] for rank in
                    profile['execution']['rank_startup']] if mode == 'load' else None
                if mode == 'load':
                    assert result['load_capture_calls'] == [0]
            if arm == 'foundry' and mode == 'load':
                log.flush()
                restored = [int(x) for x in re.findall(r'\[Foundry\] Loaded (\d+) SGLang graphs',
                    (target / 'run.log').read_text(errors='replace'))]
                result['restored_graphs'] = restored
                assert len(restored) == 1 and restored[0] > 0, restored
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


def main():
    arm, mode = sys.argv[1:3]
    OUT.mkdir(parents=True, exist_ok=True)
    foundry_config = OUT / 'foundry.toml'
    if not foundry_config.exists():
        foundry_config.write_text('base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{OUT / "foundry_archive"}"\n')
    run(arm, mode)


if __name__ == '__main__':
    main()
