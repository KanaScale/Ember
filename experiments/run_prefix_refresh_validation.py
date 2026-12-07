"""One old/new Ember comparison, retaining elastic KV and the same external API workload."""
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--previous-source',type=Path)
    parser.add_argument('--model-check',default='compare_current_stock_api.py')
    args=parser.parse_args()
    root=args.root.resolve()
    source=root/'source'
    previous=args.previous_source.resolve() if args.previous_source else root.parent/'current-stock-long-20261206/source'
    runtime=root.parent/'restore-native-pipeline-20261204/runtime-v4'
    def write(name,value):(root/name).write_text(json.dumps(value,indent=2))
    def allocation():
        state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        now=datetime.now(timezone.utc)
        assert any(a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'}
            and datetime.fromisoformat(a['start'])<=now
            and (datetime.fromisoformat(a['end'])-now).total_seconds()>300 for a in state['my_allocations'])
        assert state['monitor']['fresh'] and not state['monitor']['error']
        return state
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuids={line.split(',')[1].strip() for line in rows.splitlines() if line.split(',')[0].strip() in ('4','5','6','7')}
    def processes():
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        return [int(line.split(',')[1]) for line in rows.splitlines() if line.split(',')[0].strip() in uuids]
    write('scheduler-before.json',allocation())
    write('identity.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in (source/'ember',previous/'ember',runtime/'foundry') for p in folder.rglob('*')
        if p.is_file() and p.suffix in ('.py','.so','.cuh')})
    records,groups=[],[]
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for mode in ('save','load'):
            for label,src in (('baseline',previous),('candidate',source)):
                allocation();assert not processes()
                case=root/label;case.mkdir(exist_ok=True)
                env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_')) and k not in ('PYTHONPATH','LD_PRELOAD')}
                env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',
                    TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',PYTHONPATH=f'{src}:{runtime}',
                    FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
                    LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
                cmd=[sys.executable,str(source/'experiments'/args.model_check),
                     '--mode',mode,'--root',str(case)]
                if args.model_check=='compare_current_stock_api.py':
                    cmd+=['--engine','ember','--long-context','--profile-scheduler']
                if mode=='load':cmd+=['--reference',str(case/'ember-save/summary.json')]
                started=time.monotonic()
                with (root/f'{label}-{mode}.log').open('w') as log:
                    p=subprocess.Popen(cmd,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    groups.append(p.pid);p.wait(timeout=240)
                ready=case/f'ember-{mode}'/'ready.json'
                record=dict(case=label,mode=mode,source=str(src),command=cmd,exit_code=p.returncode,seconds=time.monotonic()-started)
                if ready.exists():record['process_startup_seconds']=json.loads(ready.read_text())['ready_monotonic']-started
                records.append(record);write('commands.json',records);print(json.dumps(record),flush=True)
                assert p.returncode==0
    finally:
        for pgid in groups:
            try:os.killpg(pgid,signal.SIGKILL)
            except ProcessLookupError:pass
        write('remaining-gpu-processes.json',processes())
        write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__=='__main__':main()
