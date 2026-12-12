"""Matched C4 EP LOAD comparison: cumulative Ember and upstream SGLang + Foundry."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time

import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-c4-foundry-warm-20261212'
ARCHIVE = OUT / 'foundry_archive'
TOML = OUT / 'foundry.toml'
SG_PYTHON = '/data/nvme2/kanascale/envs/sglang-foundry-upstream-3e966530/bin/python'
SG_SOURCE = Path('/data/nvme2/kanascale/vendor/sglang-upstream-3e966530/python')
EMBER_ARCHIVE = ROOT / 'experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2'
GPUS = ('4', '5', '6', '7')
LEASE = 'r_4b1928cd531944619aa1a0c6b557e51b'
PORT = 32473

benchmark.measure.GPUS = GPUS
benchmark.measure.LEASE = LEASE
benchmark.measure.PORT = PORT
benchmark.measure.ARCHIVE = EMBER_ARCHIVE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity():
    state = benchmark.identity()
    state['foundry_ep'] = {
        'source': str(SG_SOURCE),
        'adapter_sha256': sha(SG_SOURCE / 'sglang/srt/utils/foundry_adapter.py'),
        'server_args_sha256': sha(SG_SOURCE / 'sglang/srt/server_args.py'),
        'toml_sha256': sha(TOML),
        'sglang_python': SG_PYTHON,
    }
    return state


def allocation():
    return benchmark.measure.allocation()


def foundry_command(mode):
    cmd = [SG_PYTHON, '-m', 'sglang.launch_server',
           '--model-path', str(benchmark.measure.MODEL),
           '--served-model-name', 'Qwen3-30B-A3B',
           '--tp-size', '4', '--ep-size', '4', '--attn-dp-size', '4',
           '--dtype', 'bfloat16', '--context-length', '4096',
           '--max-running-requests', '4', '--max-total-tokens', '16384',
           '--mem-fraction-static', '0.4', '--page-size', '16',
           '--chunked-prefill-size', '128', '--attention-backend', 'fa3',
           '--cuda-graph-max-bs-decode', '4', '--disable-cuda-graph-padding',
           '--cuda-graph-backend-prefill', 'disabled',
           '--disable-radix-cache', '--moe-a2a-backend', 'deepep',
           '--deepep-mode', 'low_latency', '--moe-runner-backend', 'deep_gemm',
           '--disable-custom-all-reduce', '--enable-torch-symm-mem',
           '--disable-flashinfer-autotune', '--skip-server-warmup',
           '--host', '127.0.0.1', '--port', str(PORT)]
    if mode in ('save', 'load'):
        cmd += ['--cuda-graph-persistence', mode,
                '--cuda-graph-persistence-config', str(TOML)]
    env = benchmark.measure.environment('sglang')
    env.update(PYTHONPATH=str(SG_SOURCE), TORCHDYNAMO_DISABLE='1',
               SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
               SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK='256',
               NVSHMEM_DISABLE_NCCL='1', NCCL_IB_DISABLE='1',
               NVSHMEM_REMOTE_TRANSPORT='none',
               PYTORCH_CUDA_ALLOC_CONF='pinned_use_cuda_host_register:True,pinned_num_register_threads:8')
    if mode == 'load':
        env['FOUNDRY_MMAP_ARCHIVE'] = '1'
    return cmd, env


def c4_requests(arm, url, output_tokens=128):
    prompts = [benchmark.measure.PROMPTS[i] + f' Case 4-{i}.' for i in range(4)]
    gate = threading.Barrier(5)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(benchmark.measure.request, arm, url, prompt, output_tokens, gate)
                   for prompt in prompts]
        gate.wait(timeout=60)
        rows = [future.result() for future in futures]
    elapsed = (max(x['end_ns'] for x in rows) - min(x['start_ns'] for x in rows)) / 1e9
    return {'seconds': elapsed, 'tokens': sum(x['tokens'] for x in rows),
            'tokens_per_second': sum(x['tokens'] for x in rows) / elapsed,
            'requests': rows}


def run_stage(label, *, mode=None, arm=None):
    allocation()
    stage = OUT / label
    assert not stage.exists()
    stage.mkdir()
    if arm == 'ember':
        cmd = benchmark.command('ember', stage)
        env = benchmark.environment('ember')
    else:
        cmd, env = foundry_command(mode)
    benchmark.measure.write(stage / 'command.json', {
        'argv': cmd, 'cwd': str(ROOT), 'environment': {
            k: v for k, v in env.items() if k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
            or k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'TORCHDYNAMO_DISABLE',
                     'NVSHMEM_DISABLE_NCCL', 'NCCL_IB_DISABLE', 'NVSHMEM_REMOTE_TRANSPORT',
                     'PYTORCH_CUDA_ALLOC_CONF')}})
    result = {'stage': label, 'passed': False}
    process = None
    try:
        with (stage / 'run.log').open('w') as log:
            start = time.perf_counter_ns()
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            benchmark.measure.wait_ready(process, url)
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - start) / 1e9
            result['ready_memory_mib'] = benchmark.measure.gpu_memory()
            if mode != 'save':
                result['first_16'] = benchmark.measure.request(
                    'ember' if arm == 'ember' else 'sglang',
                    url, benchmark.measure.FIRST_PROMPT, 16)
                result['c4_warm_16'] = c4_requests(
                    'ember' if arm == 'ember' else 'sglang', url, 16)
            if arm == 'ember':
                with __import__('urllib.request', fromlist=['urlopen']).urlopen(url + '/profile', timeout=10) as response:
                    profile = json.load(response)
                benchmark.measure.write(stage / 'profile.json', profile)
                result['capture_calls'] = [x['capture_calls'] for x in
                                           profile['execution']['rank_startup']]
                assert result['capture_calls'] == [0, 0, 0, 0]
            if arm == 'ember' or mode == 'load':
                result['c4'] = c4_requests('ember' if arm == 'ember' else 'sglang', url)
            result['passed'] = True
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        benchmark.measure.write(stage / 'summary.json', result)
        benchmark.measure.write(stage / 'cleanup.json',
                                {'pid': process.pid if process else None,
                                 'returncode': process.returncode if process else None})
        benchmark.measure.wait_empty()
    if mode == 'load':
        log_text = (stage / 'run.log').read_text(errors='replace')
        restored = [int(x) for x in re.findall(r'\[Foundry\] Loaded (\d+) SGLang graphs',
                                             log_text)]
        result['restored_graphs'] = restored
        if len(restored) != 4 or any(x <= 0 for x in restored) or 'persistence disabled' in log_text:
            result['passed'] = False
            result['error'] = 'Foundry graph restoration was not verified'
            benchmark.measure.write(stage / 'summary.json', result)
            raise RuntimeError(result['error'] + ': ' + repr(restored))
        benchmark.measure.write(stage / 'summary.json', result)
    print(json.dumps({'stage': label, 'ready_s': result['popen_to_ready_seconds'],
                      'c4_tps': result.get('c4', {}).get('tokens_per_second')}), flush=True)
    return result


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert TOML.is_file() and (EMBER_ARCHIVE / 'complete.json').is_file()
    assert not ARCHIVE.exists()
    allocation()
    before = identity()
    benchmark.measure.write(OUT / 'identity_before.json', before)
    benchmark.measure.write(OUT / 'fixture.json', {
        'model': str(benchmark.measure.MODEL), 'gpus': GPUS, 'lease': LEASE,
        'parallel': {'ember': 'TP1 EP4 attention-DP4',
                     'sglang_foundry': 'TP4 EP4 attention-DP4 DeepEP DeepGEMM'},
        'max_running_requests': 4, 'context': 4096,
        'output_tokens_each': 128, 'first_output_tokens': 16,
        'c4_warm_output_tokens_each': 16,
        'scope': 'Popen to health Ready; C4 first submit to last completion on h20'})
    run_stage('native_warm', mode='native')
    assert identity() == before
    run_stage('foundry_save', mode='save')
    assert identity() == before
    manifests = list(ARCHIVE.glob('rank_*/graph_manifest.json'))
    assert len(manifests) == 4, manifests
    benchmark.measure.write(OUT / 'archive.json', {
        'manifests': {str(p.parent.name): sha(p) for p in manifests},
        'graph_files': {str(p.parent.name): len(list(p.parent.glob('graph_*.cugraph')))
                        for p in manifests},
        'archive_bytes': sum(p.stat().st_size for p in ARCHIVE.rglob('*') if p.is_file())})
    subprocess.run([SG_PYTHON, '-P', '-m', 'foundry.integration.sglang.preflight',
                    '--toml', str(TOML), '--load'], cwd=ROOT,
                   env={**os.environ, 'PYTHONPATH': str(SG_SOURCE)}, check=True)
    ember = run_stage('ember', arm='ember')
    assert identity() == before
    foundry = run_stage('sglang_foundry_load', mode='load')
    assert identity() == before
    benchmark.measure.write(OUT / 'identity_after.json', identity())
    benchmark.measure.write(OUT / 'comparison.json', {
        'ember': {'ready_s': ember['popen_to_ready_seconds'],
                  'c4_tps': ember['c4']['tokens_per_second']},
        'sglang_foundry': {'ready_s': foundry['popen_to_ready_seconds'],
                            'c4_tps': foundry['c4']['tokens_per_second']},
        'restored_graphs': foundry['restored_graphs']})


if __name__ == '__main__':
    main()
