"""One cumulative Ember A/B, inside the user's active GPU4-7 reservation."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--baseline-source', type=Path,
                        help='Compare frozen sources with the same default configuration')
    args = parser.parse_args()
    root = args.root.resolve()
    baseline_source = args.baseline_source
    source = root/'source'
    runtime = root.parent/'restore-native-pipeline-20261204/runtime-v4'
    def write(name,value):
        (root/name).write_text(json.dumps(value,indent=2))
    def allocation():
        state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        now = datetime.now(timezone.utc)
        assert any(a['state']=='active' and set(a['active_gpu_ids']) >= {'4','5','6','7'}
                   and datetime.fromisoformat(a['start']) <= now
                   and (datetime.fromisoformat(a['end'])-now).total_seconds()>300
                   for a in state['my_allocations']), 'no current allocation with sufficient remaining time'
        assert state['monitor']['fresh'] and not state['monitor']['error']
        return state
    uuid_rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuids = {line.split(',')[1].strip() for line in uuid_rows.splitlines()
             if line.split(',')[0].strip() in ('4','5','6','7')}
    def processes():
        rows = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        return [int(line.split(',')[1]) for line in rows.splitlines() if line.split(',')[0].strip() in uuids]
    write('scheduler-before.json',allocation())
    files = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
             for folder in (source/'ember',runtime/'foundry',
                            (baseline_source or source)/'ember') for p in folder.rglob('*')
             if p.is_file() and p.suffix in ('.py','.so','.cuh')}
    write('identity.json',{'files':files,'python':sys.executable})
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('LD_PRELOAD','PYTHONPATH')}
    env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
        PYTHONPATH=f'{source}:{runtime}',FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',
        FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
    records,groups = [],[]
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for label,mode in (('baseline','save'),('candidate','save'),('baseline','load'),('candidate','load')):
            allocation()
            assert not processes(),'GPUs occupied'
            case = root/label
            case.mkdir(exist_ok=True)
            args = [sys.executable,str(root/'compare_current_stock_api.py'),'--engine','ember',
                    '--mode',mode,'--root',str(case),'--validate-ember']
            if label=='candidate':
                args += ['--baseline',str(root/'baseline/ember-save/summary.json')]
                if baseline_source is None:
                    args += ['--activation-arena']
            selected_source = baseline_source if label=='baseline' and baseline_source else source
            env['PYTHONPATH'] = f'{selected_source}:{runtime}'
            if mode=='load':
                args += ['--reference',str(case/'ember-save/summary.json')]
            started = time.monotonic()
            with (root/f'{label}-{mode}.log').open('w') as log:
                p = subprocess.Popen(args,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                groups.append(p.pid)
                try:
                    p.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    raise
            record = {'case':label,'mode':mode,'args':args,'source':str(selected_source),'exit_code':p.returncode,
                      'seconds':time.monotonic()-started}
            ready = case/f'ember-{mode}/ready.json'
            if ready.exists():
                record['process_startup_seconds'] = json.loads(ready.read_text())['ready_monotonic']-started
            records.append(record)
            write('commands.json',records)
            print(json.dumps(record),flush=True)
            if p.returncode:
                raise RuntimeError(f'{label} {mode} failed')
    finally:
        for pgid in groups:
            try: os.killpg(pgid,signal.SIGKILL)
            except ProcessLookupError: pass
        write('remaining-gpu-processes.json',processes())
        write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__ == '__main__':
    main()
