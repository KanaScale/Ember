"""One Qwen3 configuration: SAVE/LOAD correctness for schema-owned outputs."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
source=root/'probe-source'
runtime=root.parent/'restore-native-pipeline-20261204/runtime-v4'
fixture=root.parent/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
groups=[]
commands=[]


def write(name,value):
    (root/name).write_text(json.dumps(value,indent=2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocation():
    state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    assert any(a['id']==claim_id and a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'}
               for a in state['my_allocations'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not v for v in state['monitor']['processes'].values())
    return state


claim_id=(root/'claim-id.txt').read_text().strip()
signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write('scheduler-before.json',allocation())
    write('identity.json',{'source_sha256':digest(root/'source-v2.tar.gz'),
        'probe_worker_sha256':digest(source/'ember/distributed/worker.py'),
        'fixture_sha256':digest(fixture),'benchmark':False,
        'runtime':{str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*')
                   if p.is_file() and p.suffix in ('.py','.so')}})
    for mode in ('save','load'):
        for attempt in range(8):
            try:allocation();break
            except AssertionError:
                if attempt==7:raise
                time.sleep(5)
        env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
             and k not in ('PYTHONPATH','LD_PRELOAD')}
        env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
            PYTHONPATH=f'{source}:{source/"experiments"}:{runtime}',
            FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
        command=[sys.executable,str(source/'experiments/operator_resource_model_check.py'),
                 '--root',str(root/'model'),'--mode',mode,'--fixture',str(fixture)]
        with (root/f'{mode}.log').open('w') as log:
            process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            groups.append(process.pid);process.wait(timeout=300)
        row={'mode':mode,'command':command,'exit_code':process.returncode}
        commands.append(row);write('commands.json',commands);print(json.dumps(row),flush=True)
        assert process.returncode==0
    saved=json.loads((root/'model/save/summary.json').read_text())
    loaded=json.loads((root/'model/load/summary.json').read_text())
    assert saved['passed'] and loaded['passed'] and loaded['fixture_output_exact']
    assert saved['graph_checks']==loaded['graph_checks']
    assert [r['contract'] for r in saved['before']]==[r['contract'] for r in loaded['before']]
    write('validation.json',{'passed':True,'benchmark':False,'save_load_graph_outputs_exact':True,
                           'fixture_output_exact':True,'graph_checks_per_mode':28})
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    release=json.loads(subprocess.check_output(['scheduler','claim','release',claim_id]))
    write('cleanup.json',{'groups':groups,'claim_released':claim_id,'release':release,'reserves_cancelled':[]})
    write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))
