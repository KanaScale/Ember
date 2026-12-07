"""One unbound and one disjoint-physical-core LOAD diagnostic on the same source."""
from pathlib import Path
from datetime import datetime,timezone
import json
import os
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
source = root/'cpu-source'
runtime = root.parent/'restore-native-pipeline-20261204/runtime-v4'
reservation = 'r_bd417c97e04d493f94ccb03a94f3e938'


def allocation():
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now=datetime.now(timezone.utc)
    assert any(a['id']==reservation and a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'}
        and (datetime.fromisoformat(a['end'])-now).total_seconds()>300 for a in state['my_allocations'])
    assert state['monitor']['fresh'] and all(not v for v in state['monitor']['processes'].values())
    return state


records,groups=[],[]
try:
    (root/'cpu-scheduler-before.json').write_text(json.dumps(allocation(),indent=2))
    for label,cpus in [('unbound',''),('bound','90,112,134,156')]:
        for attempt in range(8):
            try:allocation();break
            except AssertionError:
                if attempt==7:raise
                time.sleep(5)
        env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_')) and k not in ('PYTHONPATH','LD_PRELOAD')}
        env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
            PYTHONPATH=f'{root}:{source}:{source/"experiments"}:{runtime}',PREFILL_PROBE_CPUS=cpus,
            FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
        command=[sys.executable,str(root/'trace_model.py'),'--out',str(root/label),
            '--archive',str(root.parent/'greedy-fused-20261206/model/archive'),
            '--fixture',str(root.parent/'graph-memory-20261206/candidate/candidate/ember-load/summary.json')]
        with (root/f'{label}.log').open('w') as log:
            p=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            groups.append(p.pid);p.wait(timeout=300)
        record={'case':label,'cpus':cpus,'command':command,'exit_code':p.returncode}
        records.append(record);(root/'cpu-commands.json').write_text(json.dumps(records,indent=2));print(json.dumps(record),flush=True)
        assert p.returncode==0
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    (root/'cpu-cleanup.json').write_text(json.dumps({'groups':groups,'reservation_preserved':reservation,'claims_acquired':[]}))
