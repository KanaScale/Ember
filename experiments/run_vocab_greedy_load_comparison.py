"""Two frozen sources/archives, one LOAD each, identical measurement harness."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reservation', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    runs = root.parent
    runtime = runs / 'restore-native-pipeline-20261204/runtime-v4'
    fixture = runs / 'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
    cases = [
        ('before', runs/'graph-memory-20261206/source',
         runs/'graph-memory-20261206/candidate/candidate/ember-archive'),
        ('greedy', runs/'vocab-greedy-20261206/source',
         runs/'vocab-greedy-20261206/model/archive'),
    ]

    def write(name, value):
        (root / name).write_text(json.dumps(value, indent=2))

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def allocation():
        state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        now = datetime.now(timezone.utc)
        assert any(a['id'] == args.reservation and a['state']=='active'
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
        identity = {'fixture_sha256':digest(fixture),
            'runtime': {str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*')
                        if p.is_file() and p.suffix in ('.py','.so')},
            'harness': {p.name:digest(p) for p in root.glob('*.py')}, 'cases':{}}
        for label, source, archive in cases:
            identity['cases'][label] = {'source':str(source),'archive':str(archive),
                'source_bundle_sha256':digest(source.parent/'source-v1.tar.gz'),
                'production':{str(p.relative_to(source)):digest(p) for p in (source/'ember').rglob('*.py')},
                'archive_metadata':{str(p.relative_to(archive)):digest(p) for p in archive.rglob('*.json')}}
        write('identity.json', identity)
        for label, source, archive in cases:
            for attempt in range(8):
                try:
                    allocation()
                    break
                except AssertionError:
                    if attempt == 7: raise
                    time.sleep(5)
            env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
                   and k not in ('PYTHONPATH','LD_PRELOAD')}
            env.update(CUDA_VISIBLE_DEVICES='4,5,6,7', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NVIDIA_TF32_OVERRIDE='0',
                PYTHONPATH=f'{source}:{source / "experiments"}:{runtime}',
                FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0',
                FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
                LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
            command = [sys.executable,str(root/'compare_vocab_greedy_load.py'),
                       '--out',str(root/label),'--archive',str(archive),'--fixture',str(fixture)]
            started = time.monotonic()
            with (root/f'{label}.log').open('w') as log:
                p = subprocess.Popen(command,cwd=root,env=env,stdout=log,
                                     stderr=subprocess.STDOUT,start_new_session=True)
                groups.append(p.pid)
                p.wait(timeout=300)
            row = {'case':label,'command':command,'exit_code':p.returncode,
                   'seconds':time.monotonic()-started}
            ready = root/label/'ready.json'
            if ready.exists():
                row['process_startup_seconds'] = json.loads(ready.read_text())['ready_monotonic']-started
            records.append(row)
            write('commands.json',records)
            print(json.dumps(row),flush=True)
            assert p.returncode == 0
        a,b = [json.loads((root/label/'summary.json').read_text()) for label,_,_ in cases]
        assert a['passed'] and b['passed']
        assert a['measurement']['tokens'] == b['measurement']['tokens']
        ac,bc = dict(a['configuration']),dict(b['configuration'])
        ac.pop('model_execution');bc.pop('model_execution')
        assert ac == bc
        for key in ('prefill_tokens','decode_tokens','execution','rpc_counts','decode_batch_histogram'):
            assert a['measurement'][key] == b['measurement'][key], key
        def signature(result):
            return [{k:v for k,v in r.items() if k not in ('start','end','seconds')}
                    for r in result['measurement']['rpc_calls']]
        assert signature(a) == signature(b)
        comparison = {'passed':True,'runs_per_case':1,'order':['before','greedy'],
            'outputs_equal':True,'workload_and_rpc_sequence_equal':True, 'metrics':{}}
        for key in ('seconds','output_tokens_per_second','prefill_seconds','decode_seconds','other_seconds'):
            av,bv = a['measurement'][key],b['measurement'][key]
            comparison['metrics'][key] = {'before':av,'greedy':bv,'change_percent':100*(bv/av-1)}
        write('comparison.json',comparison)
        print(json.dumps(comparison),flush=True)
    finally:
        for group in groups:
            try: os.killpg(group,signal.SIGKILL)
            except ProcessLookupError: pass
        write('cleanup.json',{'process_groups':groups,'reservation_preserved':args.reservation,'claims_acquired':[]})
        write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__ == '__main__':
    main()
