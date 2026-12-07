"""Bounded h20 resource experiment. Requires an existing user GPU reservation.

Run using the qualified Python, outside a Foundry preload. This script never
books/cancels reservations, alters the main checkout, or upgrades dependencies.
"""
import argparse
from datetime import datetime, timezone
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
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['acceptance','measure','capacity','final','final-measure','regression'], required=True)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--revision', default='', help='isolated source/archive/output suffix for final checks')
    args = parser.parse_args()
    if args.revision and (not args.revision.isalnum() or args.stage not in ('final','final-measure','regression')):
        parser.error('revision requires an alphanumeric final-check label')
    suffix = '-' + args.revision if args.revision else ''
    root = args.root.resolve()
    job = root/(args.stage + suffix)
    job.mkdir(exist_ok=False)
    gpus = set(args.gpus.split(','))
    runtime = root.parent/'restore-native-pipeline-20261204/runtime-v4'
    oracle = root.parent/'tinyllama-20261205/job/oracle'
    model = '/home/kanascale/models/TinyLlama-1.1B-Chat-v1.0'
    records, tracked = [], {}
    def write(name, data):
        (job/name).write_text(json.dumps(data,indent=2))
    def allocation():
        state = json.loads(subprocess.check_output(['scheduler','status','--gpus',*sorted(gpus)]))
        now = datetime.now(timezone.utc)
        leases = [a for a in state['my_allocations'] if a['state']=='active'
            and set(a['active_gpu_ids']) >= gpus and datetime.fromisoformat(a['start']) <= now
            and (datetime.fromisoformat(a['end'])-now).total_seconds() > 210]
        if not leases:
            raise RuntimeError('no current own allocation covering bounded command')
        if not state['monitor']['fresh'] or state['monitor']['error']:
            raise RuntimeError('unknown GPU occupancy')
        if any(state['monitor']['processes'].get(g,[]) for g in gpus):
            # The monitor can lag just-finished workers; direct device query below
            # verifies actual emptiness, without killing any external process.
            pass
        return state, leases[0]
    ids = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuids = {line.split(',')[1].strip() for line in ids.splitlines() if line.split(',')[0].strip() in gpus}
    def processes():
        raw = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        return [int(line.split(',')[1]) for line in raw.splitlines() if line.split(',')[0].strip() in uuids]
    state, lease = allocation()
    assert len(uuids)==4 and not processes(), 'allocated GPUs are not empty'
    write('scheduler-before.json',state)
    write('runtime-sha256.json',{str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in runtime.rglob('*') if p.is_file() and p.suffix in ('.py','.so')})
    variants = (['final'] if args.stage in ('final','final-measure','regression') else
                ['capacity-old','capacity-new'] if args.stage == 'capacity' else ['a','b2','decode','shared'])
    write('source-sha256.json',{v:{str(p.relative_to(root/f'source-{v}{suffix}')):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root/f'source-{v}{suffix}').rglob('*') if p.is_file() and p.suffix in ('.py','.cuh')}
        for v in variants})
    if args.stage == 'final-measure':
        tasks = [('final','load',i) for i in range(5)]
    elif args.stage in ('final','regression'):
        tasks = [('final',mode,0) for mode in ('native','save','load')]
    elif args.stage == 'capacity':
        tasks = [(v,mode,-1) for v in variants for mode in ('save','load')]
        tasks += [(v,'load',i) for i in range(5) for v in (variants if i%2==0 else variants[::-1])]
    elif args.stage == 'acceptance':
        tasks = [(v, mode,0) for v in variants for mode in ('save','load')]
    else:
        # Fixed interleaved order, five independent process rounds.
        tasks = [(v,'load',i) for i in range(5) for v in
                 (['a','b2','shared'] if i%2==0 else ['shared','b2','a'])]
    env = {k:v for k,v in os.environ.items() if k not in ('LD_PRELOAD','FOUNDRY_MODE')}
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', NVIDIA_TF32_OVERRIDE='0', PYTHONUNBUFFERED='1',
        FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0',FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
    def remember():
        for process in psutil.Process().children(recursive=True):
            try:
                tracked[process.pid] = process.create_time()
            except psutil.Error:
                pass
    def cleanup():
        for pid,born in tracked.items():
            try:
                process=psutil.Process(pid)
                if process.create_time()==born and process.is_running() and process.status()!=psutil.STATUS_ZOMBIE:
                    process.kill()
            except psutil.Error:
                pass
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for variant, mode, repeat in tasks:
            state, lease = allocation()
            assert not processes(), 'GPU process from outside this command'
            source = root/f'source-{variant}{suffix}'
            output = job/f'{variant}-{mode}-{repeat}'
            command = [sys.executable,'-m','experiments.native_tp_resource_check','--mode',mode,
                '--model',model,'--archive',str(root/f'archive-{variant}{suffix}'),'--output',str(output),
                '--oracle',str(oracle)]
            if args.stage == 'regression':
                command = [sys.executable,'-m','experiments.native_tp_resource_regression','--mode',mode,
                    '--model','/home/kanascale/models/Qwen3-32B',
                    '--archive',str(root/('archive-final-qwen'+suffix)),'--output',str(output)]
                if mode != 'native':
                    command += ['--reference',str(job/'final-native-0')]
            elif args.stage == 'final-measure':
                command.append('--measure-only')
            elif args.stage == 'final':
                command += ['--reference',str(root/'acceptance/a-save-0')]
            elif args.stage == 'capacity':
                command += ['--blocks', '257' if variant=='capacity-new' else '40', '--concurrency','16']
                if repeat >= 0:
                    command.append('--measure-only')
                elif mode == 'load':
                    command += ['--reference',str(job/f'{variant}-save--1')]
            elif args.stage=='measure':
                command.append('--measure-only')
            elif variant!='a' or mode=='load':
                command += ['--reference',str(root/'acceptance/a-save-0')]
            env['PYTHONPATH']=f'{source}:{runtime}'
            started=time.monotonic()
            with (job/f'{variant}-{mode}-{repeat}.log').open('w') as log:
                process=subprocess.Popen(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,
                                         start_new_session=True)
                tracked[process.pid]=psutil.Process(process.pid).create_time()
                while process.poll() is None:
                    remember()
                    if time.monotonic()-started>180:
                        raise TimeoutError('bounded resource command exceeded 180s')
                    if set(processes())-set(tracked):
                        raise RuntimeError('external GPU process appeared')
                    time.sleep(1)
            record=dict(variant=variant,mode=mode,repeat=repeat,exit_code=process.returncode,
                        seconds=time.monotonic()-started,lease=lease,command=command)
            records.append(record)
            write('commands.json',records)
            print(json.dumps(record),flush=True)
            if process.returncode:
                raise RuntimeError(f'validation failed: {output}')
    finally:
        cleanup()
        write('commands.json',records)
        write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus',*sorted(gpus)])))
        write('remaining-gpu-processes.json',processes())
    print('Completed; reservation retained.',flush=True)


if __name__ == '__main__':
    main()
