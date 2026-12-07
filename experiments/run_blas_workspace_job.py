"""Run the listed GPU jobs under one claim and always release this task's claim."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
job=json.loads((root/sys.argv[1]).read_text())
gpus=job.get('gpus',['4','5','6','7'])
claim=(root/'claim-id.txt').read_text().strip()
groups=[]
records=[]


def write(name,value):
    (root/name).write_text(json.dumps(value,indent=2))


def available():
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus',*gpus]))
    assert any(a['id']==claim and a['state']=='active' and set(a['active_gpu_ids'])>=set(gpus)
               for a in state['my_allocations'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not p for p in state['monitor']['processes'].values())
    return state


signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write(job['name']+'-scheduler-before.json',available())
    for item in job['commands']:
        for attempt in range(8):
            try:available();break
            except AssertionError:
                if attempt==7:raise
                time.sleep(5)
        env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
             and k not in ('PYTHONPATH','LD_PRELOAD')}
        env.update(job['env']);env.update(item.get('env',{}))
        command=[sys.executable,*item['args']]
        with (root/(item['name']+'.log')).open('w') as log:
            started=time.monotonic()
            process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            groups.append(process.pid);process.wait(timeout=item.get('timeout',300))
        row={'name':item['name'],'command':command,'exit_code':process.returncode,'start_monotonic':started}
        if item.get('ready') and (root/item['ready']).exists():
            row['startup_seconds']=json.loads((root/item['ready']).read_text())['ready_monotonic']-started
        records.append(row);write(job['name']+'-commands.json',records);print(json.dumps(row),flush=True)
        assert process.returncode==0
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    release=json.loads(subprocess.check_output(['scheduler','claim','release',claim]))
    write(job['name']+'-cleanup.json',{'groups':groups,'claim_released':claim,'release':release,'reserves_cancelled':[]})
