"""Run under an existing GPU4-7 reservation; preserve it after cleanup."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
source = root / 'source'
runtime = root.parent / 'restore-native-pipeline-20261204/runtime-v4'
fixture = root.parent / 'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
reservation = 'r_bd417c97e04d493f94ccb03a94f3e938'


def write(name, value):
    (root / name).write_text(json.dumps(value, indent=2))


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4', '5', '6', '7']))
    now = datetime.now(timezone.utc)
    assert any(a['id'] == reservation and a['state'] == 'active'
        and set(a['active_gpu_ids']) >= {'4','5','6','7'}
        and datetime.fromisoformat(a['start']) <= now
        and (datetime.fromisoformat(a['end'])-now).total_seconds() > 300
        for a in state['my_allocations'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert all(not state['monitor']['processes'][g] for g in ('4','5','6','7'))
    return state


groups, records = [], []
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write('scheduler-before.json', allocation())
    write('identity.json', {'source_sha256': hashlib.sha256((root/'source-v1.tar.gz').read_bytes()).hexdigest(),
        'fixture_sha256': hashlib.sha256(fixture.read_bytes()).hexdigest(),
        'runtime': {str(p.relative_to(runtime)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in runtime.rglob('*') if p.is_file() and p.suffix in ('.py','.so')}})
    for mode in ('save','load'):
        for attempt in range(8):
            try: allocation(); break
            except AssertionError:
                if attempt == 7: raise
                time.sleep(5)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
               and k not in ('PYTHONPATH','LD_PRELOAD')}
        env.update(CUDA_VISIBLE_DEVICES='4,5,6,7', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NVIDIA_TF32_OVERRIDE='0',
            PYTHONPATH=f'{source}:{runtime}', FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0',
            FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
        command = [sys.executable, str(source/'experiments/vocab_greedy_model_check.py'),
                   '--mode',mode,'--root',str(root/'model'),'--fixture',str(fixture)]
        start = time.monotonic()
        with (root/f'{mode}.log').open('w') as log:
            process = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            groups.append(process.pid)
            process.wait(timeout=300)
        record = {'mode':mode,'command':command,'exit_code':process.returncode,'seconds':time.monotonic()-start}
        ready = root/'model'/mode/'ready.json'
        if ready.exists():record['process_startup_seconds']=json.loads(ready.read_text())['ready_monotonic']-start
        records.append(record);write('commands.json',records);print(json.dumps(record),flush=True)
        assert process.returncode == 0
finally:
    for group in groups:
        try:os.killpg(group,signal.SIGKILL)
        except ProcessLookupError:pass
    write('cleanup.json', {'process_groups':groups,'reservation_preserved':reservation,'claims_acquired':[]})
    write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))
