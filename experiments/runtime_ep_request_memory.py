"""Measure live GPU memory during the same four-request EP service workload."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

import pynvml
import runtime_ep_initplan_acceptance as base
from runtime_ep_cute_cache_acceptance import allocation


ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-request-memory-20261211'
GROUPS = (
    ('baseline', ROOT / 'experiments/runs/ep-initplan-qwen3-30b-a3b-20261211/archive-ep4-initplan', False),
    ('fused', ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused', True),
)


def run(label, archive, fused):
    lease, allocated_at = allocation()
    target = OUT / label
    target.mkdir(parents=True, exist_ok=False)
    base.ARCHIVE = archive
    argv = base.command('load', target / 'workers')
    if fused:
        argv.insert(argv.index('--port'), '--ep-fused-moe')
    env = base.environment()
    base.write(target / 'command.json', dict(argv=argv, lease=lease, allocated_at=allocated_at,
          environment={k: v for k, v in env.items() if k.startswith('EMBER_') or k == 'CUDA_VISIBLE_DEVICES'},
          archive_sha256=hashlib.sha256((archive / 'complete.json').read_bytes()).hexdigest()))
    process = None
    try:
        with (target / 'run.log').open('w') as log:
            started = time.perf_counter_ns()
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{base.PORT}'
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{label} exited {process.returncode}')
                try:
                    with urlopen(url + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError(f'{label} did not become Ready')
            ready = (time.perf_counter_ns() - started) / 1e9
            memory = base.memory()
            with urlopen(url + '/profile', timeout=10) as response:
                profile = json.load(response)
            pynvml.nvmlInit()
            handles = {gpu: pynvml.nvmlDeviceGetHandleByIndex(int(gpu)) for gpu in base.GPU_IDS}
            samples = []
            stop = threading.Event()
            def sample():
                while not stop.is_set():
                    samples.append({gpu: pynvml.nvmlDeviceGetMemoryInfo(handle).used // 1048576
                                    for gpu, handle in handles.items()})
                    stop.wait(.05)
            monitor = threading.Thread(target=sample, daemon=True)
            monitor.start()
            barrier = threading.Barrier(5)
            def one(prompt):
                barrier.wait(timeout=30)
                return base.request(url, prompt, 128)
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = [pool.submit(one, prompt) for prompt in base.FOUR_PROMPTS]
                barrier.wait(timeout=30)
                batch_started = time.perf_counter_ns()
                rows = [job.result() for job in jobs]
            stop.set()
            monitor.join()
            pynvml.nvmlShutdown()
            elapsed = (time.perf_counter_ns() - batch_started) / 1e9
            count = sum(len(row['answer']['token_ids']) for row in rows)
            result = dict(label=label, ready_seconds=ready, ready_memory_mib=memory,
                          peak_request_memory_mib={gpu: max(row[gpu] for row in samples)
                                                   for gpu in base.GPU_IDS},
                          memory_samples=len(samples),
                          capture_calls=[rank['capture_calls'] for rank in profile['execution']['rank_startup']],
                          request_seconds=[row['elapsed_seconds'] for row in rows],
                          token_counts=[len(row['answer']['token_ids']) for row in rows],
                          batch_seconds=elapsed, output_tokens_per_second=count/elapsed,
                          outputs=[row['answer']['token_ids'] for row in rows])
            base.write(target / 'summary.json', result)
            print(json.dumps({k: v for k, v in result.items() if k != 'outputs'}), flush=True)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        base.wait_clean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base.write(OUT / 'identity_before.json', base.identity())
    for group in GROUPS:
        run(*group)
    base.write(OUT / 'identity_after.json', base.identity())


if __name__ == '__main__':
    main()
