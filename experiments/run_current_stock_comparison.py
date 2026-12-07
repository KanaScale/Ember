"""One bounded comparison; stock processes never receive Ember import paths."""
from datetime import datetime, timezone
import argparse
import base64
import csv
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--long-context',action='store_true')
    parser.add_argument('--load-rounds',type=int,default=1,
                        help='Independent LOAD processes; alternate engine order between rounds')
    args=parser.parse_args()
    if args.load_rounds < 1: parser.error('--load-rounds must be positive')
    root = args.root.resolve()
    old = root.parent/'stock-load-20261204'
    source = args.source.resolve() if args.source else root.parent/'auto-kv-20261205/source'
    runtime = root.parent/'restore-native-pipeline-20261204/runtime-v4'
    identity = json.loads((old/'stock-identity.json').read_text())
    def verify():
        for folder, hashes in ((old/'sglang-original', identity['sglang_source_files']),
                               (old/'stock-runtime', identity['foundry_original_files'])):
            for name, expected in hashes.items():
                assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == expected, name
        for name, digest, size in csv.reader((old/'foundry-original-RECORD.csv').read_text().splitlines()):
            if name.startswith('foundry/') and digest.startswith('sha256='):
                data = (old/'stock-runtime'/name).read_bytes()
                actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
                assert actual == digest.split('=', 1)[1] and len(data) == int(size), name
    verify()
    def write(name, value):
        (root/name).write_text(json.dumps(value, indent=2))
    write('stock-identity.json', identity)
    write('ember-identity.json', {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in (source/'ember', runtime/'foundry') for p in folder.rglob('*')
        if p.is_file() and p.suffix in ('.py','.so','.cuh')})
    (root/'foundry.toml').write_text(f'base_addr = 0x600000000000\nregion_size = "256GB"\nworkspace_root = "{root / "sglang-archive"}"\n')
    records, tracked = [], {}
    def allocation():
        state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        now = datetime.now(timezone.utc)
        assert any(a['state']=='active' and set(a['active_gpu_ids']) >= {'4','5','6','7'}
            and datetime.fromisoformat(a['start']) <= now
            and (datetime.fromisoformat(a['end'])-now).total_seconds() > 270
            for a in state['my_allocations']), 'insufficient current allocation'
        assert state['monitor']['fresh'] and not state['monitor']['error']
        return state
    uuids = {line.split(',')[1].strip() for line in subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines()
        if line.split(',')[0].strip() in ('4','5','6','7')}
    def processes():
        return [int(line.split(',')[1]) for line in subprocess.check_output(
            ['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
            if line.split(',')[0].strip() in uuids]
    write('scheduler-before.json', allocation())
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        runs = [('sglang','save',0),('ember','save',0)]
        for round_id in range(1,args.load_rounds+1):
            order = ('sglang','ember') if round_id % 2 else ('ember','sglang')
            runs.extend((kind,'load',round_id) for kind in order)
        for kind,mode,round_id in runs:
            allocation()
            assert not processes(), 'GPUs occupied'
            case = root
            if mode=='load' and args.load_rounds>1:
                case = root/f'round-{round_id:02d}'
                if not case.exists():
                    case.mkdir()
                    (case/'foundry.toml').write_text((root/'foundry.toml').read_text())
                    (case/'ember-archive').symlink_to(root/'ember-archive',target_is_directory=True)
            env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
                   and k not in ('LD_PRELOAD','PYTHONPATH')}
            env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',
                LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH',''))
            if kind=='sglang':
                env['PYTHONPATH']=f'{old / "sglang-original/python"}:{old / "stock-runtime"}'
                env.update(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0',
                    TORCHDYNAMO_DISABLE='1',SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',NVSHMEM_DISABLE_NCCL='1',
                    NCCL_IB_DISABLE='1',NVSHMEM_REMOTE_TRANSPORT='none')
            else:
                env['PYTHONPATH']=f'{source}:{runtime}'
                env.update(FOUNDRY_KERNEL_ATTR_COPY='1',FOUNDRY_KERNEL_ATTR_VERIFY='0',
                           FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0')
            command=[sys.executable,str(root/'compare_current_stock_api.py'),'--engine',kind,'--mode',mode,'--root',str(case)]
            if args.long_context:command += ['--long-context']
            if mode=='load': command += ['--reference',str(root/f'{kind}-save/summary.json')]
            start=time.monotonic()
            with (case/f'{kind}-{mode}.log').open('w') as log:
                process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    for child in psutil.Process().children(recursive=True):
                        try: tracked[child.pid]=child.create_time()
                        except psutil.Error: pass
                    if time.monotonic()-start > 240: raise TimeoutError('bounded comparison exceeded 240s')
                    time.sleep(.5)
            record=dict(engine=kind,mode=mode,round=round_id,exit_code=process.returncode,command=command,
                pythonpath=env['PYTHONPATH'],seconds=time.monotonic()-start)
            ready=case/f'{kind}-{mode}/ready.json'
            if ready.exists(): record['process_startup_seconds']=json.loads(ready.read_text())['ready_monotonic']-start
            records.append(record); write('commands.json',records)
            print(json.dumps(record),flush=True)
            if process.returncode: raise RuntimeError(f'{kind} {mode} failed')
        verify()
        write('stock-postcheck.json', {'all_source_and_wheel_hashes_match':True})
    finally:
        for pid,born in tracked.items():
            try:
                p=psutil.Process(pid)
                if p.create_time()==born and p.is_running(): p.kill()
            except psutil.Error: pass
        write('remaining-gpu-processes.json',processes())
        write('scheduler-after.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__=='__main__': main()
