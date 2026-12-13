"""Matched EP4 LOAD startup and C1/C4/C16 throughput on GPU0-3."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from urllib.request import urlopen

import runtime_ep_three_framework_comparison as measure

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-concurrency-three-way-20261212'
CLAIM = 'c_eda426d00aac40d1a6351c0d236b8676'
measure.GPUS = ('0', '1', '2', '3')
measure.LEASE = CLAIM
measure.ARCHIVE = ROOT / 'experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2'
original_command = measure.command
original_environment = measure.environment


def command(arm, output):
    cmd = original_command(arm, output)
    if arm == 'ember':
        cmd += ['--ep-attention-dp', '--ep-decode-relay', '--admission-window-ms', '5']
    return cmd


def environment(arm):
    env = original_environment(arm)
    if arm == 'ember':
        env.update(EMBER_EP_EAGER_PREFILL='0', EMBER_EP_SMALL_EXPERTS='1',
                   EMBER_EP_EXECUTION_FUSION='1', EMBER_EP_INPUT_STAGING='1',
                   EMBER_EP_PLAN_REUSE='1', EMBER_EP_VOCAB_SHARD='1')
    return env


def identity():
    state = measure.identity()
    extra = ('ember/models/expert_parallel.py', 'ember/models/small_moe.py',
             'ember/models/moe_route.py', 'ember/models/tp_fastpath.py',
             'ember/scheduling/scheduler.py', 'ember/scheduling/token_relay.py', 'ember/distributed/engine.py',
             'experiments/runtime_ep_concurrency_three_way.py')
    state['extra_sources'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in extra}
    return state


def scenarios(arm, url):
    rows = {}
    for concurrency in (1, 4, 16):
        prompts = [measure.PROMPTS[i % len(measure.PROMPTS)] +
                   f' Case {concurrency}-{i}.' for i in range(concurrency)]
        if concurrency == 1:
            answers = [measure.request(arm, url, prompts[0], 128)]
        else:
            gate = threading.Barrier(concurrency + 1)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(measure.request, arm, url, prompt, 128, gate)
                           for prompt in prompts]
                gate.wait(timeout=60)
                answers = [future.result() for future in futures]
        elapsed = (max(x['end_ns'] for x in answers) -
                   min(x['start_ns'] for x in answers)) / 1e9
        rows[str(concurrency)] = dict(seconds=elapsed,
            tokens=sum(x['tokens'] for x in answers),
            tokens_per_second=sum(x['tokens'] for x in answers) / elapsed,
            requests=answers)
        print(json.dumps({'arm': arm, 'concurrency': concurrency,
                          'tokens_per_second': rows[str(concurrency)]['tokens_per_second']}), flush=True)
    return rows


def run_arm(arm):
    measure.allocation()
    output = OUT / arm
    output.mkdir()
    cmd, env = command(arm, output), environment(arm)
    measure.write(output / 'command.json', {'argv': cmd,
        'environment': {k: v for k, v in env.items() if k.startswith('EMBER_') or
                         k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH')}})
    result = {'arm': arm, 'passed': False}
    process = None
    try:
        with (output / 'run.log').open('w') as log:
            started = time.perf_counter_ns()
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{measure.PORT}'
            measure.wait_ready(process, url)
            result['popen_to_ready_seconds'] = (time.perf_counter_ns() - started) / 1e9
            result['ready_memory_mib'] = measure.gpu_memory()
            if arm == 'ember':
                with urlopen(url + '/profile', timeout=10) as response:
                    profile = json.load(response)
                measure.write(output / 'profile.json', profile)
                result['capture_calls'] = [x['capture_calls'] for x in
                    profile['execution']['rank_startup']]
                assert result['capture_calls'] == [0, 0, 0, 0]
            result['first_16'] = measure.request(arm, url, measure.FIRST_PROMPT, 16)
            result['scenarios'] = scenarios(arm, url)
            result['passed'] = True
            measure.write(output / 'summary.json', result)
            print(json.dumps({'arm': arm, 'ready_s': result['popen_to_ready_seconds'],
                              'c1': result['scenarios']['1']['tokens_per_second'],
                              'c4': result['scenarios']['4']['tokens_per_second'],
                              'c16': result['scenarios']['16']['tokens_per_second']}), flush=True)
    except BaseException as exc:
        result['error'] = repr(exc)
        measure.write(output / 'summary.json', result)
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        measure.write(output / 'cleanup.json', {'pid': process.pid if process else None,
                                                 'returncode': process.returncode if process else None})
        measure.wait_empty()


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    assert (measure.ARCHIVE / 'complete.json').is_file()
    try:
        measure.allocation()
        OUT.mkdir()
        before = identity()
        measure.write(OUT / 'identity_before.json', before)
        measure.write(OUT / 'fixture.json', {'gpus': measure.GPUS, 'claim': CLAIM,
            'model': str(measure.MODEL), 'concurrency': [1, 4, 16],
            'output_tokens_each': 128, 'resident_request_limit': 4})
        for arm in ('ember', 'sglang', 'vllm'):
            run_arm(arm)
            assert identity() == before, f'source identity changed after {arm}'
        measure.write(OUT / 'identity_after.json', identity())
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
