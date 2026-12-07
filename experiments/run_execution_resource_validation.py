"""Bounded, single-pass resource-contract acceptance on h20 GPU 0-3."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--task', choices=('contracts', 'auto-kv'), default='contracts')
    args = parser.parse_args()
    root = args.root.resolve()
    source = root/'source'
    auto_kv = args.task == 'auto-kv'
    previous = root.parent/('execution-resources-20261205' if auto_kv else 'resource-schema-20261205')
    baseline_source = previous/('source' if auto_kv else 'source-final-v4')
    runtime = root.parent/'restore-native-pipeline-20261204/runtime-v4'
    job = root/'validation'
    job.mkdir(exist_ok=False)
    records, tracked = [], {}

    def write(name, value):
        (job/name).write_text(json.dumps(value, indent=2))

    def allocation():
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '0', '1', '2', '3']))
        now = datetime.now(timezone.utc)
        leases = [lease for lease in state['my_allocations'] if lease['state'] == 'active'
            and set(lease['active_gpu_ids']) >= {'0', '1', '2', '3'}
            and datetime.fromisoformat(lease['start']) <= now
            and (datetime.fromisoformat(lease['end']) - now).total_seconds() > 270]
        assert leases and state['monitor']['fresh'] and not state['monitor']['error'], 'no valid allocation'
        return state

    uuids = {line.split(',')[1].strip() for line in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines()
        if line.split(',')[0].strip() in ('0', '1', '2', '3')}

    def processes():
        return [int(line.split(',')[1]) for line in subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True).splitlines()
            if line.split(',')[0].strip() in uuids]

    def cleanup():
        for pid, born in tracked.items():
            try:
                process = psutil.Process(pid)
                if process.create_time() == born and process.is_running():
                    process.kill()
            except psutil.Error:
                pass

    write('scheduler-before.json', allocation())
    assert len(uuids) == 4 and not processes(), 'allocated GPUs are occupied'
    write('identity.json', {label: {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py', '.so', '.cuh')}
        for label, folder in [('baseline', baseline_source), ('candidate', source), ('runtime', runtime)]})
    env = {k: v for k, v in os.environ.items() if k not in ('LD_PRELOAD', 'FOUNDRY_MODE')}
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', NVIDIA_TF32_OVERRIDE='0', PYTHONUNBUFFERED='1',
        FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0', FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH', ''))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        tasks = [('baseline', 'load'), ('candidate', 'save'), ('candidate', 'load')]
        if auto_kv:
            tasks.insert(0, ('baseline', 'save'))
        for label, mode in tasks:
            allocation()
            assert not processes(), 'external or lingering GPU process'
            code = baseline_source if label == 'baseline' else source
            archive = (root/f'archive-{label}' if auto_kv else
                       previous/'archive-final-v4' if label == 'baseline' else root/'archive')
            env['PYTHONPATH'] = f'{code}:{runtime}'
            output = job/f'{label}-{mode}'
            script = 'native_tp_auto_kv_check.py' if auto_kv else 'native_tp_resource_contract_check.py'
            command = [sys.executable, str(source/'experiments'/script),
                '--mode', mode, '--archive', str(archive), '--output', str(output)]
            if auto_kv:
                if label == 'candidate':
                    command += ['--auto', '--baseline', str(job/'baseline-load')]
                if mode == 'load':
                    command += ['--reference', str(job/f'{label}-save')]
            elif label != 'baseline':
                command += ['--reference', str(job/'baseline-load')]
            started = time.monotonic()
            with (job/f'{label}-{mode}.log').open('w') as log:
                process = subprocess.Popen(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT)
                while process.poll() is None:
                    for child in psutil.Process().children(recursive=True):
                        try:
                            tracked[child.pid] = child.create_time()
                        except psutil.Error:
                            pass
                    if time.monotonic() - started > 240:
                        raise TimeoutError('resource validation exceeded 240s')
                    time.sleep(1)
            records.append(dict(label=label, mode=mode, command=command,
                exit_code=process.returncode, seconds=time.monotonic() - started))
            write('commands.json', records)
            print(json.dumps(records[-1]), flush=True)
            if process.returncode:
                raise RuntimeError(f'validation failed: {output}')
    finally:
        cleanup()
        write('commands.json', records)
        write('remaining-gpu-processes.json', processes())
        write('scheduler-after.json', json.loads(subprocess.check_output(
            ['scheduler', 'status', '--gpus', '0', '1', '2', '3'])))
    print('Completed; existing reservation retained.', flush=True)


if __name__ == '__main__':
    main()
