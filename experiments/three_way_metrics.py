"""Prepare, run, and summarize a same-host three-arm Qwen3 TP4 service comparison.

No GPU work occurs in prepare/summarize. Run is deliberately explicit and
checks the GPU scheduler by default; an authorized borrowed allocation can be
recorded in the config for a one-off run.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


ARMS = ('sglang_plain', 'sglang_foundry', 'ember')
CASES = (
    ('short_decode', [128], 128, 'cold'),
    ('balanced_c16', [512] * 16, 128, 'cold'),
    ('long_prefill_c64', [2048] * 64, 32, 'cold'),
    ('shared_prefix_c16_cold', [2048] * 16, 64, 'cold'),
    ('shared_prefix_c16_warm', [2048] * 16, 64, 'warm'),
    ('mixed_c16', [128, 512, 1024, 2048] * 4, 64, 'cold'),
    ('long_context_c4', [3072] * 4, 128, 'cold'),
)


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def config(path: Path):
    cfg = json.loads(path.read_text())
    for key in ('model', 'output', 'sglang_python', 'sglang_source',
                'sglang_foundry_python', 'foundry_runtime', 'ember_python',
                'ember_source', 'ember_runtime', 'stock_baseline_root'):
        if key not in cfg:
            raise ValueError(f'config lacks {key}')
    cfg['output'] = str(Path(cfg['output']).resolve())
    cfg['port'] = int(cfg.get('port', 31979))
    cfg['gpus'] = [int(x) for x in cfg.get('gpus', [4, 5, 6, 7])]
    if cfg['gpus'] != [4, 5, 6, 7]:
        raise ValueError('this qualified TP4 design uses GPU 4–7')
    if Path(cfg['sglang_python']).resolve() != Path(cfg['sglang_foundry_python']).resolve():
        raise ValueError('both SGLang arms must use the same Python environment')
    return cfg


def fixture_prompt(tokenizer, seed: str, size: int, *, common_text=None):
    body = (f'{seed}. The city has a library, a river and a railway station. '
            'Explain the sequence of observations in plain language. ')
    text = (common_text + '\n\n' if common_text is not None else '') + body * (size // 8 + 16)
    source = tokenizer.encode(text, add_special_tokens=True)
    ids = source[:size]
    prompt = tokenizer.decode(ids)
    actual = tokenizer.encode(prompt, add_special_tokens=True)
    if actual != ids:
        raise ValueError(f'encode/decode round trip failed: {seed}, {size}')
    return {'text': prompt, 'input_ids': ids}


def prepare(cfg):
    fixture_path = Path(cfg['output']) / 'fixture.json'
    if fixture_path.exists():
        raise FileExistsError(fixture_path)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    shared_source = tokenizer.encode(('Common source passage about a library and a river. ' * 350),
                                     add_special_tokens=True)
    common_text = tokenizer.decode(shared_source[:1600])
    cases = []
    for name, lengths, output_tokens, cache in CASES:
        prompts = []
        for i, length in enumerate(lengths):
            shared = common_text if name.startswith('shared_prefix') else None
            prompts.append(fixture_prompt(tokenizer, f'{name} request {i:03d}', length,
                                          common_text=shared))
        if name == 'shared_prefix_c16_warm':
            prompts = next(c['prompts'] for c in cases if c['name'] == 'shared_prefix_c16_cold')
        if name == 'shared_prefix_c16_cold':
            first = prompts[0]['input_ids']
            shared_tokens = min(next((i for i, (a, b) in enumerate(zip(first, p['input_ids']))
                                      if a != b), len(first)) for p in prompts[1:])
            if shared_tokens < 1536 or len({tuple(p['input_ids']) for p in prompts}) != len(prompts):
                raise ValueError('shared prefix fixture is not distinct with >=1536 common tokens')
        if any(len(p['input_ids']) + output_tokens > 4096 for p in prompts):
            raise ValueError(f'{name} exceeds context 4096')
        cases.append({'name': name, 'prompts': prompts, 'output_tokens': output_tokens,
                      'cache': cache})
    result = {'model': cfg['model'], 'tokenizer': type(tokenizer).__name__,
              'cases': cases, 'shared_prefix_tokens': shared_tokens}
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    result['sha256'] = digest
    write(fixture_path, result)
    print(json.dumps({'fixture': str(fixture_path),
                      'sha256': digest, 'cases': len(cases)}))


def gpu_memory(gpus):
    output = subprocess.check_output([
        'nvidia-smi', '--id=' + ','.join(map(str, gpus)),
        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    return {int(fields[0].strip()): int(fields[1].strip()) for row in output.splitlines()
            if (fields := row.split(',')) and len(fields) == 2}


def gpu_processes(gpus):
    output = subprocess.check_output([
        'nvidia-smi', '--id=' + ','.join(map(str, gpus)),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    return [int(x.strip()) for x in output.splitlines() if x.strip()]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(cfg):
    roots = {
        'sglang': Path(cfg['sglang_source']),
        'foundry_original': Path(cfg['foundry_runtime']) / 'foundry',
        'ember': Path(cfg['ember_source']) / 'ember',
        'ember_runtime': Path(cfg['ember_runtime']) / 'foundry',
    }
    result = {}
    for name, root in roots.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        files = [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py', '.so', '.cuh')]
        hashes = [(p.relative_to(root).as_posix(), file_sha256(p)) for p in sorted(files)]
        result[name] = {'root': str(root.resolve()), 'files': len(hashes),
                        'sha256': hashlib.sha256(json.dumps(hashes).encode()).hexdigest()}
    for name in ('config.json', 'model.safetensors.index.json'):
        path = Path(cfg['model']) / name
        if path.exists():
            result[name] = file_sha256(path)
    result['model'] = str(Path(cfg['model']).resolve())
    for name in ('sglang_python', 'sglang_foundry_python', 'ember_python'):
        if not Path(cfg[name]).is_file():
            raise FileNotFoundError(cfg[name])
    result['python'] = {name: str(Path(cfg[name]).resolve()) for name in
                        ('sglang_python', 'sglang_foundry_python', 'ember_python')}
    return result


def verify_stock(cfg):
    stock = Path(cfg['stock_baseline_root'])
    if Path(cfg['sglang_source']).resolve() != (stock / 'sglang-original/python').resolve():
        raise ValueError('SGLang source differs from the frozen stock baseline')
    if Path(cfg['foundry_runtime']).resolve() != (stock / 'stock-runtime').resolve():
        raise ValueError('Foundry runtime differs from the original stock wheel')
    identity_data = json.loads((stock / 'stock-identity.json').read_text())
    for folder, hashes in ((stock / 'sglang-original', identity_data['sglang_source_files']),
                           (stock / 'stock-runtime', identity_data['foundry_original_files'])):
        for name, expected in hashes.items():
            if file_sha256(folder / name) != expected:
                raise AssertionError(f'stock source digest differs: {folder / name}')
    count = 0
    with (stock / 'foundry-original-RECORD.csv').open(newline='') as stream:
        for name, digest, size in csv.reader(stream):
            if name.startswith('foundry/') and digest.startswith('sha256='):
                path = stock / 'stock-runtime' / name
                actual = base64.urlsafe_b64encode(bytes.fromhex(file_sha256(path))).decode().rstrip('=')
                if actual != digest.split('=', 1)[1] or path.stat().st_size != int(size):
                    raise AssertionError(f'original Foundry RECORD differs: {name}')
                count += 1
    return {'stock_identity': str(stock / 'stock-identity.json'),
            'wheel_record_files_verified': count}


def allocation(cfg, created_claims):
    if cfg.get('borrowed_gpu_permission'):
        return {'manual_permission': cfg['borrowed_gpu_permission']}, {
            'kind': 'permission_from_reservation_holder',
            'owner': cfg['borrowed_gpu_permission'], 'gpu_ids': cfg['gpus']}
    command = ['scheduler', 'status', '--gpus', *map(str, cfg['gpus'])]
    state = json.loads(subprocess.check_output(command, text=True))
    if not state['monitor']['fresh'] or state['monitor']['error']:
        raise RuntimeError('gpu-scheduler monitor is not fresh')
    now = datetime.fromisoformat(state['now'])
    def active(value):
        return (value['state'] == 'active' and
                set(map(str, cfg['gpus'])) <= set(map(str, value['active_gpu_ids'])) and
                datetime.fromisoformat(value['start']) <= now and
                (datetime.fromisoformat(value['end']) - now).total_seconds() > 600)
    lease = next((a for a in state['my_allocations'] if active(a)), None)
    if lease is None:
        prior = {a['id'] for a in state['my_allocations']}
        subprocess.run(['scheduler', 'claim', 'acquire', '--gpus',
                        *map(str, cfg['gpus'])], check=True)
        state = json.loads(subprocess.check_output(command, text=True))
        now = datetime.fromisoformat(state['now'])
        lease = next((a for a in state['my_allocations'] if active(a)), None)
        if lease is None:
            raise RuntimeError('claim did not create a valid allocation')
        if lease['kind'] == 'claim' and lease['id'] not in prior:
            created_claims.append(lease['id'])
    return state, lease


def environment(cfg, arm):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, cfg['gpus'])),
               OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               NVIDIA_TF32_OVERRIDE='0')
    if arm == 'ember':
        env['PYTHONPATH'] = f"{cfg['ember_source']}:{cfg['ember_runtime']}"
        env.update(FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0',
                   FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0')
        if cfg.get('ember_blas_workspace_library'):
            env['EMBER_BLAS_WORKSPACE_LIBRARY'] = cfg['ember_blas_workspace_library']
    else:
        env['PYTHONPATH'] = cfg['sglang_source'] + (
            ':' + cfg['foundry_runtime'] if arm == 'sglang_foundry' else '')
        env.update(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
                   SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0', TORCHDYNAMO_DISABLE='1',
                   SGLANG_JIT_DEEPGEMM_PRECOMPILE='0', NVSHMEM_DISABLE_NCCL='1',
                   NCCL_IB_DISABLE='1', NVSHMEM_REMOTE_TRANSPORT='none')
    if cfg.get('ld_library_path'):
        env['LD_LIBRARY_PATH'] = cfg['ld_library_path'] + ':' + env.get('LD_LIBRARY_PATH', '')
    return env


def command(cfg, arm, mode, directory):
    root = Path(cfg['output'])
    if arm == 'ember':
        return [cfg['ember_python'], str(Path(cfg['ember_source']) / 'experiments' /
                'three_way_metrics_server.py'), '--model', cfg['model'],
                '--archive', str(root / 'ember-archive'), '--mode', mode,
                '--output', str(directory), '--port', str(cfg['port'])]
    python = cfg['sglang_python'] if arm == 'sglang_plain' else cfg['sglang_foundry_python']
    args = [python, '-m', 'sglang.launch_server', '--model-path', cfg['model'],
            '--tp-size', '4', '--host', '127.0.0.1', '--port', str(cfg['port']),
            '--dtype', 'bfloat16', '--context-length', '4096',
            '--max-running-requests', '64', '--max-total-tokens', '262144',
            '--mem-fraction-static', '0.6', '--page-size', '16',
            '--chunked-prefill-size', '128', '--attention-backend', 'flashinfer',
            '--cuda-graph-backend-decode', 'full',
            '--cuda-graph-backend-prefill', 'disabled',
            '--cuda-graph-max-bs-decode', '64', '--cuda-graph-bs-decode',
            '1', '2', '4', '8', '16', '32', '64',
            '--disable-custom-all-reduce', '--enable-torch-symm-mem',
            '--enforce-disable-flashinfer-allreduce-fusion',
            '--stream-interval', '1', '--random-seed', '0']
    if arm == 'sglang_foundry':
        args += ['--cuda-graph-persistence', mode,
                 '--cuda-graph-persistence-config', str(root / 'foundry.toml')]
    return args


def request(url, arm, prompt, count, barrier):
    body = ({'prompt': prompt, 'max_new_tokens': count} if arm == 'ember' else
            {'text': prompt, 'sampling_params': {'temperature': 0,
             'max_new_tokens': count, 'ignore_eos': True}, 'stream': True})
    path = '/generate_stream' if arm == 'ember' else '/generate'
    req = Request(url + path, data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
    barrier.wait(timeout=60)
    started = time.perf_counter()
    ids, arrivals, events, done, metadata = [], [], [], False, {}
    with urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                done = True
                break
            item = json.loads(data)
            if 'error' in item:
                raise RuntimeError(item['error'])
            metadata = item.get('meta_info') or metadata
            current = item['output_ids']
            if current[:len(ids)] != ids:
                raise AssertionError('SSE token sequence is not cumulative')
            t = time.perf_counter() - started
            arrivals.extend([t] * (len(current) - len(ids)))
            events.append({'seconds': t, 'token_count': len(current)})
            ids = current
    ended = time.perf_counter()
    if not done or len(ids) != count:
        raise AssertionError(f'incomplete SSE output: {len(ids)} / {count}')
    return {'tokens': ids, 'arrivals_seconds': arrivals, 'events': events,
            'server_metadata': metadata,
            'ttft_seconds': arrivals[0],
            'tpot_seconds': (arrivals[-1] - arrivals[0]) / (count - 1),
            'total_seconds': ended - started, 'start': started, 'end': ended}


def wave(url, arm, case, gpus):
    prompts = [p['text'] for p in case['prompts']]
    barrier = threading.Barrier(len(prompts) + 1)
    stop = threading.Event()
    samples = [{'seconds': time.perf_counter(), 'mib': gpu_memory(gpus)}]
    def sample():
        while not stop.is_set():
            samples.append({'seconds': time.perf_counter(), 'mib': gpu_memory(gpus)})
            stop.wait(0.25)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futures = [pool.submit(request, url, arm, prompt, case['output_tokens'], barrier)
                       for prompt in prompts]
            barrier.wait(timeout=60)
            replies = [f.result() for f in futures]
    finally:
        stop.set()
        monitor.join()
    elapsed = max(r['end'] for r in replies) - min(r['start'] for r in replies)
    for prompt, reply in zip(case['prompts'], replies):
        reported = reply['server_metadata'].get('prompt_tokens')
        if reported is not None and reported != len(prompt['input_ids']):
            raise AssertionError(f'prompt token count differs: {reported} / {len(prompt["input_ids"])}')
    return {'requests': replies, 'makespan_seconds': elapsed,
            'output_tokens_per_second': len(replies) * case['output_tokens'] / elapsed,
            'memory_samples': samples,
            'peak_memory_mib': {str(g): max(s['mib'][g] for s in samples) for g in gpus}}


def wait_ready(process, url, arm, timeout=360):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited before Ready: {process.returncode}')
        try:
            with urlopen(url + '/health', timeout=1) as response:
                if response.status == 200 and (arm != 'ember' or
                                               json.load(response).get('status') == 'ready'):
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.1)
    raise TimeoutError('server did not become Ready')


def is_task_process(pid, root_pid, known):
    if pid in known:
        return True
    current = pid
    for _ in range(20):
        if current == root_pid:
            known.add(pid)
            return True
        try:
            status = Path(f'/proc/{current}/status').read_text()
            current = int(next(line.split()[1] for line in status.splitlines()
                               if line.startswith('PPid:')))
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            return False
        if current <= 1:
            return False
    return False


def own_gpu_processes(process, gpus, known):
    return [pid for pid in gpu_processes(gpus)
            if is_task_process(pid, process.pid, known)]


def stop_server(process, gpus, known=None):
    known = set() if known is None else known
    own_gpu_processes(process, gpus, known)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        remaining = own_gpu_processes(process, gpus, known)
        if not remaining:
            return
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(0.5)
    raise RuntimeError('GPU processes remain after stopping this arm')


def run_one(cfg, arm, mode, name, case=None):
    root = Path(cfg['output'])
    directory = root / 'runs' / name
    directory.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', cfg['port']))
    cmd = command(cfg, arm, mode, directory)
    env = environment(cfg, arm)
    write(directory / 'command.json', {'command': cmd, 'pythonpath': env['PYTHONPATH'],
                                       'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES']})
    url = f"http://127.0.0.1:{cfg['port']}"
    row = {'arm': arm, 'mode': mode, 'name': name, 'passed': False}
    process = None
    started = None
    known = set()
    try:
        with (directory / 'server.log').open('w') as log:
            started = time.perf_counter()
            process = subprocess.Popen(cmd, env=env, cwd=cfg['ember_source'] if arm == 'ember'
                                       else cfg['sglang_source'], stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            wait_ready(process, url, arm)
            row['startup_seconds'] = time.perf_counter() - started
            row['ready_memory_mib'] = gpu_memory(cfg['gpus'])
            canary = request(url, arm, 'Continue the alphabet after A, B, C:', 8,
                             threading.Barrier(1))
            row['canary_tokens'] = canary['tokens']
            if arm == 'ember' and mode == 'load':
                startup = json.loads((directory / 'startup.json').read_text())
                assert all(r['cuda_capture_calls'] == r['capture_calls'] == 0
                           for r in startup['execution']['rank_startup'])
            if arm == 'sglang_foundry' and mode == 'load':
                log.flush()
                assert (directory / 'server.log').read_text().count('Loaded 7 SGLang graphs') == 4
            if arm != 'ember':
                log.flush()
                output = (directory / 'server.log').read_text()
                assert '[Ember TP4' not in output and 'continuing natively' not in output
                assert "'disable_custom_all_reduce': True" in output
                assert "'enable_torch_symm_mem': True" in output
            if case is not None:
                row['input_lengths'] = [len(p['input_ids']) for p in case['prompts']]
                row['idle_memory_mib'] = gpu_memory(cfg['gpus'])
                if case['cache'] == 'warm':
                    row['warmup'] = wave(url, arm, case, cfg['gpus'])
                row['measurement'] = wave(url, arm, case, cfg['gpus'])
                row['after_memory_mib'] = gpu_memory(cfg['gpus'])
                if arm == 'ember':
                    with urlopen(url + '/stats', timeout=10) as response:
                        row['execution_stats'] = json.load(response)
            row['passed'] = True
    finally:
        if process is not None:
            stop_server(process, cfg['gpus'], known)
        if started is not None:
            row['process_wall_seconds'] = time.perf_counter() - started
        if mode == 'save':
            archive = root / ('ember-archive' if arm == 'ember' else 'sglang-archive')
            if archive.exists():
                row['archive_bytes'] = sum(p.stat().st_size for p in archive.rglob('*') if p.is_file())
        write(directory / 'summary.json', row)
    return row


def run(cfg, rounds, resume=False):
    root = Path(cfg['output'])
    fixture = json.loads((root / 'fixture.json').read_text())
    assert fixture['model'] == cfg['model']
    assert fixture['sha256'] == hashlib.sha256(json.dumps(
        {k: v for k, v in fixture.items() if k != 'sha256'}, sort_keys=True).encode()).hexdigest()
    if resume:
        if not (root / 'qualification.json').exists():
            raise RuntimeError('qualification did not complete')
        initial_identity = json.loads((root / 'identity-before.json').read_text())
        if identity(cfg) != initial_identity:
            raise AssertionError('source/runtime identity changed before resume')
        verify_stock(cfg)
        records = json.loads((root / 'progress.json').read_text())
    else:
        if (root / 'runs').exists():
            raise FileExistsError('runs directory already exists; use a fresh output directory')
        if (root / 'foundry.toml').exists():
            raise FileExistsError(root / 'foundry.toml')
        initial_identity = identity(cfg)
        stock_preflight = verify_stock(cfg)
        root.mkdir(parents=True, exist_ok=True)
        (root / 'runs').mkdir()
        (root / 'foundry.toml').write_text(
            f'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{root / "sglang-archive"}"\n')
        write(root / 'identity-before.json', initial_identity)
        write(root / 'stock-preflight.json', stock_preflight)
        records = []
    created_claims = []
    save_canaries = {}
    def brief(row):
        return {'name': row['name'], 'arm': row['arm'], 'mode': row['mode'],
                'passed': row['passed'], 'startup_seconds': row.get('startup_seconds'),
                'output_tokens_per_second': row.get('measurement', {}).get('output_tokens_per_second')}
    try:
        state, lease = allocation(cfg, created_claims)
        write(root / 'scheduler-before.json', state)
        write(root / 'allocation.json', lease)
        if not resume:
            for arm in ('sglang_foundry', 'ember'):
                allocation(cfg, created_claims)
                saved = run_one(cfg, arm, 'save', f'prepare-{arm}')
                save_canaries[arm] = saved['canary_tokens']
                records.append(brief(saved))
                write(root / 'progress.json', records)
            qualification = {}
            for arm in ARMS:
                allocation(cfg, created_claims)
                mode = 'native' if arm == 'sglang_plain' else 'load'
                qualification[arm] = run_one(cfg, arm, mode, f'qualification-{arm}')
            write(root / 'qualification.json', qualification)
            reference = qualification['sglang_plain']['canary_tokens']
            if any(row['canary_tokens'] != reference for row in qualification.values()):
                raise AssertionError('qualification canary outputs differ across arms')
            for arm in ('sglang_foundry', 'ember'):
                if qualification[arm]['canary_tokens'] != save_canaries[arm]:
                    raise AssertionError(f'{arm} SAVE/LOAD canary differs')
        finished = {row['name'] for row in records}
        for round_id in range(rounds):
            order = ARMS[round_id % 3:] + ARMS[:round_id % 3]
            for case in fixture['cases']:
                for arm in order:
                    allocation(cfg, created_claims)
                    name = f'round-{round_id+1:02d}-{case["name"]}-{arm}'
                    if name in finished:
                        continue
                    mode = 'native' if arm == 'sglang_plain' else 'load'
                    row = run_one(cfg, arm, mode, name, case)
                    records.append(brief(row))
                    write(root / 'progress.json', records)
                    print(json.dumps({'name': name, 'startup_seconds': row['startup_seconds'],
                        'tokens_per_second': row['measurement']['output_tokens_per_second']}), flush=True)
    finally:
        try:
            write(root / 'identity-after.json', identity(cfg))
            write(root / 'stock-postcheck.json', verify_stock(cfg))
        finally:
            remaining = gpu_processes(cfg['gpus'])
            released = []
            if not remaining:
                for claim in created_claims:
                    subprocess.run(['scheduler', 'claim', 'release', claim], check=True)
                    released.append(claim)
            write(root / 'cleanup.json', {'created_claims': created_claims,
                                          'released_claims': released,
                                          'reserves_cancelled': [],
                                          'gpu_processes': remaining})
    if json.loads((root / 'identity-after.json').read_text()) != initial_identity:
        raise AssertionError('source/runtime identity changed during comparison')
    write(root / 'run-complete.json', {'passed': True, 'rounds': rounds,
                                       'arms': list(ARMS), 'cases': len(fixture['cases'])})


def quantiles(values):
    ordered = sorted(values)
    return {'mean': statistics.mean(ordered), 'p50': ordered[math.ceil(.50 * len(ordered)) - 1],
            'p95': ordered[math.ceil(.95 * len(ordered)) - 1],
            'p99': ordered[math.ceil(.99 * len(ordered)) - 1]}


def summarize(cfg):
    root = Path(cfg['output'])
    completed = json.loads((root / 'run-complete.json').read_text())
    if not completed['passed']:
        raise RuntimeError('comparison did not complete')
    fixture = json.loads((root / 'fixture.json').read_text())
    rows = [json.loads(p.read_text()) for p in sorted((root / 'runs').glob('round-*/summary.json'))]
    if len(rows) != completed['rounds'] * len(fixture['cases']) * len(ARMS) or any(
            not r['passed'] for r in rows):
        raise RuntimeError('missing or failed measured arm')
    report = {'cases': {}, 'startup_seconds': {}, 'output_equality': {},
              'output_divergence': {}, 'comparisons': {}, 'high_variation': []}
    for case in fixture['cases']:
        name = case['name']
        group = [r for r in rows if r['name'].split('-', 2)[2].startswith(name + '-')]
        report['cases'][name] = {}
        by_arm = {}
        for arm in ARMS:
            arms = [r for r in group if r['arm'] == arm]
            by_arm[arm] = arms
            if len(arms) != completed['rounds']:
                raise RuntimeError(f'missing {name} / {arm}')
            rate = [r['measurement']['output_tokens_per_second'] for r in arms]
            ttft = [q['ttft_seconds'] for r in arms for q in r['measurement']['requests']]
            tpot = [q['tpot_seconds'] for r in arms for q in r['measurement']['requests']]
            report['cases'][name][arm] = {
                'rounds': len(arms), 'throughput_token_s': rate,
                'throughput_mean': statistics.mean(rate),
                'throughput_stdev': statistics.stdev(rate) if len(rate) > 1 else None,
                'ttft_seconds': quantiles(ttft), 'tpot_seconds': quantiles(tpot),
                'peak_memory_mib': [r['measurement']['peak_memory_mib'] for r in arms],
                'after_memory_mib': [r['after_memory_mib'] for r in arms],
                'startup_seconds': [r['startup_seconds'] for r in arms]}
            if len(rate) > 1 and statistics.stdev(rate) / statistics.mean(rate) > .05:
                report['high_variation'].append(f'{name}/{arm}/throughput')
        for index in range(min(map(len, by_arm.values()))):
            reference = [r['tokens'] for r in by_arm['sglang_plain'][index]['measurement']['requests']]
            for arm in ARMS[1:]:
                actual = [r['tokens'] for r in by_arm[arm][index]['measurement']['requests']]
                key = f'{name}-round-{index+1}-{arm}'
                report['output_equality'][key] = actual == reference
                if actual != reference:
                    report['output_divergence'][key] = next(
                        {'request': request_id, 'position': position,
                         'plain': expected, arm: received}
                        for request_id, (a, b) in enumerate(zip(reference, actual))
                        for position, (expected, received) in enumerate(zip(a, b))
                        if expected != received)
        comparisons = {}
        for before, after in (('sglang_plain', 'sglang_foundry'),
                              ('sglang_foundry', 'ember'), ('sglang_plain', 'ember')):
            a, b = report['cases'][name][before], report['cases'][name][after]
            comparisons[f'{before}_to_{after}'] = {
                'throughput_change_pct': 100 * (b['throughput_mean'] / a['throughput_mean'] - 1),
                'ttft_mean_change_pct': 100 * (b['ttft_seconds']['mean'] / a['ttft_seconds']['mean'] - 1),
                'tpot_mean_change_pct': 100 * (b['tpot_seconds']['mean'] / a['tpot_seconds']['mean'] - 1),
                'startup_mean_change_pct': 100 * (statistics.mean(b['startup_seconds']) /
                                                   statistics.mean(a['startup_seconds']) - 1),
            }
        report['comparisons'][name] = comparisons
    for arm in ARMS:
        values = [r['startup_seconds'] for r in rows if r['arm'] == arm]
        report['startup_seconds'][arm] = {'values': values, 'mean': statistics.mean(values),
                                           'stdev': statistics.stdev(values) if len(values) > 1 else None}
        if len(values) > 1 and statistics.stdev(values) / statistics.mean(values) > .05:
            report['high_variation'].append(f'{arm}/startup')
    report['passed'] = all(report['output_equality'].values())
    write(root / 'aggregate.json', report)
    lines = ['# 三组指标汇总', '', f'完整输出逐 token 一致：{report["passed"]}', '',
             '| 场景 | 普通 SG | SG + Foundry | Ember | Ember / 普通 SG | Ember / SG + Foundry |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in report['cases']:
        by_arm = report['cases'][name]
        comparisons = report['comparisons'][name]
        lines.append('| ' + name + ' | ' + ' | '.join(
            f'{by_arm[arm]["throughput_mean"]:.3f}' for arm in ARMS) + ' | ' +
            f'{comparisons["sglang_plain_to_ember"]["throughput_change_pct"]:+.2f}% | ' +
            f'{comparisons["sglang_foundry_to_ember"]["throughput_change_pct"]:+.2f}% |')
    lines += ['', '吞吐单位：输出 token/s。逐轮启动、TTFT、TPOT、显存和分叉见 `aggregate.json`。',
              '原始事件、输出和服务日志见 `runs/`。']
    (root / 'aggregate.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'aggregate': str(root / 'aggregate.json'), 'passed': report['passed'],
                      'cases': len(report['cases'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('prepare', 'run', 'summarize'):
        child = commands.add_parser(action)
        child.add_argument('--config', type=Path, required=True)
        if action == 'run':
            child.add_argument('--rounds', type=int, default=1)
            child.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = config(args.config)
    if args.action == 'prepare':
        prepare(cfg)
    elif args.action == 'run':
        if args.rounds < 1:
            parser.error('--rounds must be positive')
        run(cfg, args.rounds, args.resume)
    else:
        summarize(cfg)


if __name__ == '__main__':
    main()
