"""Prepare norm graphs, then one matched LOAD per cumulative optimization."""
from datetime import datetime, timezone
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
runtime = runs/'restore-native-pipeline-20261204/runtime-v4'
fixture = runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
reservation = 'r_bd417c97e04d493f94ccb03a94f3e938'
cases = [
    ('baseline',runs/'greedy-fused-20261206/source',runs/'greedy-fused-20261206/model/archive'),
    ('affinity',root/'affinity-source',runs/'greedy-fused-20261206/model/archive'),
    ('prepared',root/'source',root/'model/archive'),
]


def write(name,value):
    (root/name).write_text(json.dumps(value,indent=2))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def allocation():
    state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now = datetime.now(timezone.utc)
    assert any(a['id']==reservation and a['state']=='active'
               and set(a['active_gpu_ids']) >= {'4','5','6','7'}
               and datetime.fromisoformat(a['start']) <= now
               and (datetime.fromisoformat(a['end'])-now).total_seconds()>300
               for a in state['my_allocations'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not state['monitor']['processes'][g] for g in ('4','5','6','7'))
    return state


groups,commands = [],[]


def run(label,source,arguments):
    for attempt in range(8):
        try:
            allocation()
            break
        except AssertionError:
            if attempt==7: raise
            time.sleep(5)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('PYTHONPATH','LD_PRELOAD')}
    env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
        PYTHONPATH=f'{source}:{source / "experiments"}:{runtime}',
        FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',
        FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
        LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
    command = [sys.executable,*map(str,arguments)]
    start = time.monotonic()
    with (root/f'{label}.log').open('w') as log:
        p = subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        groups.append(p.pid)
        p.wait(timeout=300)
    row = {'case':label,'command':command,'exit_code':p.returncode,'seconds':time.monotonic()-start}
    ready = root/('model/save' if label=='save' else label)/'ready.json'
    if ready.exists(): row['process_startup_seconds'] = json.loads(ready.read_text())['ready_monotonic']-start
    commands.append(row);write('commands.json',commands);print(json.dumps(row),flush=True)
    assert p.returncode==0


signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write('scheduler-before.json',allocation())
    write('identity.json',{'source_sha256':digest(root/'source-v2.tar.gz'),'fixture_sha256':digest(fixture),
        'runtime':{str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*') if p.is_file() and p.suffix in ('.py','.so')},
        'harness':{p.name:digest(p) for p in root.glob('*.py')},
        'cases':{label:{'source':str(source),'source_sha256':digest(root/'source-affinity.tar.gz' if label=='affinity' else root/'source-v2.tar.gz' if label=='prepared' else source.parent/'source-v1.tar.gz'),
                        'archive':str(archive)} for label,source,archive in cases}})
    run('norm-check',root/'source',[root/'source/experiments/prefill_norm_check.py','--out',root/'norm-check.json'])
    run('save',root/'source',[root/'source/experiments/vocab_greedy_model_check.py',
        '--mode','save','--root',root/'model','--fixture',fixture])
    for label,source,archive in cases:
        run(label,source,[root/'source/experiments/compare_vocab_greedy_load.py',
            '--out',root/label,'--archive',archive,'--fixture',fixture])
    rows = {label:json.loads((root/label/'summary.json').read_text()) for label,_,_ in cases}
    first = rows['baseline']
    for row in rows.values():
        assert row['passed'] and row['measurement']['tokens']==first['measurement']['tokens']
        for key in ('prefill_tokens','decode_tokens','execution','rpc_counts','decode_batch_histogram'):
            assert row['measurement'][key]==first['measurement'][key]
        def signature(r):
            return [{k:v for k,v in x.items() if k not in ('start','end','seconds')} for x in r['measurement']['rpc_calls']]
        assert signature(row)==signature(first)
    comparison = {'passed':True,'runs_per_case':1,'outputs_and_workload_equal':True,'pairs':{}}
    for base in ('baseline','affinity'):
        comparison['pairs'][base] = {}
        for key in ('seconds','output_tokens_per_second','prefill_seconds','decode_seconds','other_seconds'):
            a,b = rows[base]['measurement'][key],rows['prepared']['measurement'][key]
            comparison['pairs'][base][key] = {'baseline':a,'prepared':b,'change_percent':100*(b/a-1)}
    write('comparison.json',comparison);print(json.dumps(comparison),flush=True)
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    write('cleanup.json',{'process_groups':groups,'reservation_preserved':reservation,'claims_acquired':[]})
    write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))
