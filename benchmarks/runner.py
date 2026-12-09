"""Opt-in client execution against a dedicated, externally managed server."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import signal
import time

from .core import AIPERF_VERSION, ROOT, digest, read, write
from .report import normalize


def verify_lease(allocation_id, gpus):
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *map(str, gpus)], text=True))
    if not state['monitor']['fresh'] or state['monitor']['error']:
        raise RuntimeError('GPU scheduler observations are unavailable')
    now = datetime.datetime.fromisoformat(state['now'])
    leases = [a for a in state['my_allocations'] if a['id'] == allocation_id and a['state'] == 'active'
              and set(map(str, gpus)) <= set(map(str, a['active_gpu_ids']))
              and datetime.datetime.fromisoformat(a['start']) <= now < datetime.datetime.fromisoformat(a['end'])]
    if not leases:
        raise RuntimeError('A current allocation covering the serving GPUs is required')
    return state


def execute(planned, output, *, allocation_id=None, server_manifest=None, cpu_mock=False):
    output = Path(output)
    if not cpu_mock:
        if ROOT != Path('/home/kanascale/Ember').resolve():
            raise RuntimeError('Run real serving benchmarks on h20, from its canonical worktree')
        server = read(server_manifest) if server_manifest else {}
        for field in ('framework', 'revision', 'model', 'gpus', 'args', 'fresh_process', 'dedicated'):
            if field not in server:
                raise ValueError(f'Server provenance lacks {field}')
        if not server['fresh_process'] or not server['dedicated']:
            raise ValueError('Use a fresh dedicated server for each scenario, then let this runner warm it if needed')
        if server['framework'] != planned['framework'] or server['model'] != planned['model'] or server['gpus'] != planned['gpus']:
            raise ValueError('Server identity does not match the plan')
        if not server['revision'] or server['revision'].startswith('FILL_'):
            raise ValueError('Record the actual server revision')
        allocation = verify_lease(allocation_id, planned['gpus'])
    else:
        server, allocation = {'framework': 'cpu_mock'}, None
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'plan.json', planned)
    write(output / 'server.json', server)
    if allocation is not None:
        write(output / 'allocation.json', allocation)
    commands = planned['stages']
    binary = commands[0]['command'][0]
    record = {'passed': False, 'cpu_mock': cpu_mock, 'stages': [], 'owns_server': False}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    start = time.monotonic()
    try:
        version = subprocess.check_output([binary, '--version'], text=True, stderr=subprocess.STDOUT, timeout=30).strip()
        if AIPERF_VERSION not in version.split():
            raise RuntimeError(f'Expected AIPerf {AIPERF_VERSION}, got {version}')
        write(output / 'client.json', {'version': version, 'executable': binary})
        write(output / 'workspace.json', {
            'root': str(ROOT),
            'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'status': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
            'benchmark_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (ROOT/'benchmarks').rglob('*.py')},
            'server_identity_source': 'operator manifest; not automatically attested by HTTP'})
        if digest(planned['dataset_path']) != planned['dataset']['sha256']:
            raise ValueError('Prepared dataset changed after planning')
        for stage in commands:
            if not cpu_mock:
                verify_lease(allocation_id, planned['gpus'])
            with (output / (stage['name'] + '.log')).open('w', encoding='utf-8') as log:
                proc = subprocess.Popen(stage['command'], cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=(os.name != 'nt'))
                try:
                    code = proc.wait(timeout=planned['load'].get('timeout_seconds', 900))
                except BaseException:
                    if os.name != 'nt':
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name != 'nt': os.killpg(proc.pid, signal.SIGKILL)
                        else: proc.kill()
                        proc.wait()
                    raise
            record['stages'].append({'name': stage['name'], 'exit_code': code})
            if code:
                raise subprocess.CalledProcessError(code, stage['command'])
            if stage['name'] == 'warmup':
                warm = dict(planned, expected_requests=planned['dataset']['rows'])
                check = normalize(output/'warmup/profile_export_aiperf.json', warm)
                if not check['validated']:
                    raise ValueError('Warmup failed: ' + str(check['validation_errors']))
        export = output / 'measure/profile_export_aiperf.json'
        normalized = normalize(export, planned)
        write(output / 'normalized.json', normalized)
        if not normalized['validated']:
            raise ValueError(normalized['validation_errors'])
        record['passed'] = True
    except BaseException as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        record['wall_seconds'] = time.monotonic() - start
        record['allocation_cleanup'] = 'External server owner retains allocation; this client creates/releases none'
        write(output / 'run.json', record)
    return record
