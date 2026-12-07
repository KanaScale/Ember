"""One LOAD per operator-resource setting, identical source and timing order."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
runs = root.parent
source = runs/'operator-resources-20261206/source'
runtime = runs/'restore-native-pipeline-20261204/runtime-v4'
fixture = runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
cases = [('off',runs/'prefill-borrow-20261206/model/archive'),
         ('on',runs/'operator-resources-20261206/model/archive')]
claim = (root/'claim-id.txt').read_text().strip()
groups, commands = [], []


def write(name, value):
    (root/name).write_text(json.dumps(value,indent=2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocation():
    state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    assert any(a['id']==claim and a['state']=='active' and
               set(a['active_gpu_ids']) >= {'4','5','6','7'} for a in state['my_allocations'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not v for v in state['monitor']['processes'].values())
    return state


signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write('scheduler-before.json',allocation())
    write('identity.json',{'source':str(source),
        'source_sha256':digest(source.parent/'source-v2.tar.gz'),
        'production':{str(p.relative_to(source)):digest(p) for p in (source/'ember').rglob('*.py')},
        'fixture_sha256':digest(fixture),
        'runtime':{str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*')
                   if p.is_file() and p.suffix in ('.py','.so')},
        'harness':{p.name:digest(p) for p in root.glob('*.py')},
        'archives':{label:{'path':str(archive),'metadata':{
            str(p.relative_to(archive)):digest(p) for p in archive.rglob('*.json')
            if p.name in ('ember.json','complete.json')}} for label,archive in cases}})
    for label,archive in cases:
        for attempt in range(8):
            try:allocation();break
            except AssertionError:
                if attempt==7:raise
                time.sleep(5)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
               and k not in ('PYTHONPATH','LD_PRELOAD')}
        env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
            PYTHONPATH=f'{source}:{source/"experiments"}:{runtime}',
            FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',
            FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
        command = [sys.executable,str(root/'compare_vocab_greedy_load.py'),'--out',str(root/label),
                   '--archive',str(archive),'--fixture',str(fixture)]
        if label=='on':command.append('--operator-resources')
        with (root/f'{label}.log').open('w') as log:
            start = time.monotonic()
            process = subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,
                                       start_new_session=True)
            groups.append(process.pid)
            process.wait(timeout=300)
        row = {'case':label,'command':command,'exit_code':process.returncode,
               'process_start_monotonic':start}
        ready = root/label/'ready.json'
        if ready.exists():row['process_startup_seconds']=json.loads(ready.read_text())['ready_monotonic']-start
        commands.append(row);write('commands.json',commands);print(json.dumps(row),flush=True)
        assert process.returncode==0
    rows = {label:json.loads((root/label/'summary.json').read_text()) for label,_ in cases}
    a,b = rows['off'],rows['on']
    assert a['passed'] and b['passed']
    assert {k:v for k,v in b['configuration'].items() if k!='operator_resources'}==a['configuration']
    for key in ('tokens','prefill_tokens','decode_tokens','execution','rpc_counts','decode_batch_histogram'):
        assert a['measurement'][key]==b['measurement'][key],key
    def signature(row):
        return [{k:v for k,v in r.items() if k not in ('start','end','seconds')}
                for r in row['measurement']['rpc_calls']]
    assert signature(a)==signature(b)
    result = {'passed':True,'runs_per_case':1,'outputs_and_workload_equal':True,'metrics':{}}
    for key in ('seconds','output_tokens_per_second','prefill_seconds','decode_seconds','other_seconds'):
        x,y = a['measurement'][key],b['measurement'][key]
        result['metrics'][key]={'off':x,'on':y,'change_percent':100*(y/x-1)}
    result['memory_mib']={label:rows[label]['measurement']['memory_mib'] for label,_ in cases}
    result['startup_seconds']={r['case']:r['process_startup_seconds'] for r in commands}
    write('comparison.json',result);print(json.dumps(result),flush=True)
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    release = json.loads(subprocess.check_output(['scheduler','claim','release',claim]))
    write('cleanup.json',{'process_groups':groups,'claim_released':claim,'release':release,'reserves_cancelled':[]})
    write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))
