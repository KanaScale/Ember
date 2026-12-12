"""Exercise the new single-rank worker path at batch four on h20."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from runtime_single_gpu_startup import ROOT, OUT, PORT, allocation, command_for, env_for, write


def main():
    allocation()
    target = OUT / 'ember_modern_verify'
    target.mkdir(parents=True, exist_ok=False)
    fixture = json.loads((ROOT / 'experiments/runs/runtime-four-metrics-official-20261210/fixture.json').read_text())
    prompts = fixture['four_prompts']
    baseline = json.loads((ROOT / 'experiments/runs/runtime-four-metrics-official-20261210/ember/summary.json').read_text())
    expected = [row['text'] for row in baseline['four']['requests']]
    argv = command_for('ember_modern', 'load')
    env = env_for('ember_modern', 'load')
    process = None
    try:
        with (target / 'run.log').open('w') as log:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            url = f'http://127.0.0.1:{PORT}'
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'worker exited {process.returncode}')
                try:
                    with urlopen(url + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError('TP1 worker not Ready')
            barrier = threading.Barrier(5)
            def request(prompt):
                barrier.wait(timeout=30)
                body = {'prompt': prompt, 'max_new_tokens': 32}
                data = Request(url + '/generate', data=json.dumps(body).encode(),
                    headers={'Content-Type': 'application/json'})
                with urlopen(data, timeout=120) as response:
                    return json.load(response)
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(request, prompt) for prompt in prompts]
                barrier.wait(timeout=30)
                rows = [future.result() for future in futures]
            with urlopen(url + '/profile', timeout=10) as response:
                profile = json.load(response)
            result = {'requests': [{'tokens': len(row['token_ids']), 'text': row['text']}
                                   for row in rows],
                      'equal_tp4_reference': [row['text'] == text for row, text in zip(rows, expected)],
                      'load_capture_calls': [rank['capture_calls'] for rank in
                                             profile['execution']['rank_startup']],
                      'planned_batch_sizes': profile['execution']['planned_batch_sizes']}
            write(target / 'summary.json', result)
            assert result['equal_tp4_reference'] == [True] * 4
            assert result['load_capture_calls'] == [0]
            print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == '__main__':
    main()
