"""One h20 allocation per independent extension check; logs remain under runs."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from experiments.text_allocation import save, sha, scheduler, source


def stamp():
    data = source()
    for p in Path('experiments').glob('extension*.py'):
        data['files'][str(p)] = sha(p)
    return data


def main(folder, n, task, stages):
    import pynvml as nv
    nv.nvmlInit()
    folder.mkdir(exist_ok=False)
    before = stamp()
    save(folder/'before.json',before)
    (folder/'changes.patch').write_bytes(sp.check_output(['git','diff','--binary']))
    d = scheduler('status')
    m = d['monitor']
    assert m['fresh'] and not m['error']
    idle = [g for g in '45670123' if g in d['available_gpu_ids'] and not m['processes'][g] and
        int(sp.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.used','--format=csv,noheader,nounits'])) < 8]
    # Use the P45/P50 baseline group for the C64 comparison when available.
    groups = ('0123','4567') if task=='dense' else ('4567','0123')
    gpus = next((group[:n] for group in ([g for g in order if g in idle] for order in groups) if len(group)>=n),[])
    if task=='release' and n==8 and len(idle)==8:
        gpus = list('45670123')
    requested = os.environ.get('EMBER_TEST_DEVICES')
    if requested:
        gpus = requested.split(',')
        assert len(set(gpus))==n and set(gpus)<=set(idle)
    assert len(gpus)==n, 'not enough idle devices'
    handles = [nv.nvmlDeviceGetHandleByIndex(int(g)) for g in gpus]
    rt = Path('experiments/runs/restore-native-pipeline-20261204/runtime-v4').resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(gpus), OMP_NUM_THREADS='4',
        PYTHONPATH=str(Path.cwd())+':'+str(rt), LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
        PYTHONDONTWRITEBYTECODE='1', FOUNDRY_PER_GRAPH_READY='1', FOUNDRY_EXEC_POOL_PREWARM='1',
        FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0', FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0')
    if task=='canary':
        cfg=folder.parents[1]/'mla-20261217/mla-p35a-bench/command.json'
        env.update({k:v for k,v in json.loads(cfg.read_text())['env'].items()
                    if k.startswith('EMBER_') and k!='EMBER_EXPERIMENT_GPUS'})
    if task in ('release','storage'):
        run = 'native-p15c-service' if task=='release' else 'native-p19aextcheck-bench'
        cfg = folder.parents[1]/'service-20261217'/run/'command.json'
        env.update({k:v for k,v in json.loads(cfg.read_text())['env'].items()
                    if k.startswith('EMBER_') and k not in ('EMBER_IMPORT_AUDIT','EMBER_EXPERIMENT_GPUS')})
    if task in ('front','mtp','entry','continuous','fair','sample') and not (task=='continuous' and n>1):
        env.update(LD_PRELOAD=str(rt/'foundry/libcuda_hook.so'), FOUNDRY_MODE='load', EMBER_FOUNDRY_REEXEC='1')
    save(folder/'settings.json',{k:v for k,v in env.items() if k.startswith(('EMBER_','FOUNDRY_'))})
    save(folder/'runtime.json',{p.name:sha(p) for p in (rt/'foundry').glob('*') if p.suffix in ('.py','.so')})
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP,stop)
    signal.signal(signal.SIGTERM,stop)
    from datetime import datetime
    now = datetime.fromisoformat(d['now'])
    covered = gpus[:4] if task=='release' else gpus
    lease = next((r for r in d['my_allocations'] if r['state']=='active' and
                  r['kind']=='reservation' and set(covered)<=set(r['active_gpu_ids']) and
                  datetime.fromisoformat(r['start'])<=now<datetime.fromisoformat(r['end'])),None)
    if lease is None and task=='release':
        raise RuntimeError('release test needs reserved first group')
    if lease is None:
        lease = scheduler('claim','acquire','--gpus',*gpus)['lease']
    try:
        save(folder/'lease.json',lease)
        print(lease,flush=True)
        assert set(covered)<=set(lease['active_gpu_ids'])
        if task=='release':
            extra = scheduler('claim','acquire','--gpus',*gpus[4:])['lease']
            save(folder/'second-lease.json',extra)
            assert set(gpus[4:])==set(extra['active_gpu_ids'])
        save(folder/'devices.json',gpus)
        if task=='numerics':
            env['EMBER_GPU_TESTS']='1'
            with (folder/'test.log').open('w') as log:
                sp.run([sys.executable,'-B','-m','unittest','tests.test_ep_execution_numerics'],
                       env=env,stdout=log,stderr=sp.STDOUT,check=True)
            print((folder/'test.log').read_text()[-240:],flush=True)
            return
        if task=='dense':
            assert n==4
            env.update(PYTHONPATH=str(Path.cwd()), EMBER_EXPERIMENT_GPUS=','.join(gpus))
            for action in stages:
                tag = 'native-p19a'+folder.name+'-'+action
                sp.run(['taskset','-c','90-179' if int(gpus[0])>=4 else '0-89',sys.executable,
                    '-B','-m','experiments.feature_validation',lease['id'],'native',action,
                    'p19a'+folder.name,tag],env=env,check=True)
            return
        fixture = Path(os.environ['EMBER_HYBRID_RUN'])/'archive' if 'EMBER_HYBRID_RUN' in os.environ else None
        def inventory_of(root):
            return {str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
        if task=='storage':
            fixture=folder.parents[1]/'service-20261217/archive-p17a'
        if task=='canary':
            model_archive=folder.parents[1]/'mla-20261217/archive-p33a'
            save(folder/'mla.json',inventory_of(model_archive))
        if fixture:
            save(folder/'fixture.json',inventory_of(fixture))
        for stage in stages:
            print(stage,flush=True)
            if task in ('mtp','continuous'):
                env['FOUNDRY_MODE'] = 'save' if stage=='save' else 'load'
            if (task in ('vision','visual_batch') and n==1) or (task=='hybrid' and stage=='control'):
                env.update(LD_PRELOAD=str(rt/'foundry/libcuda_hook.so'),FOUNDRY_MODE='load',EMBER_FOUNDRY_REEXEC='1')
            elif task=='hybrid':
                for key in ('LD_PRELOAD','FOUNDRY_MODE','EMBER_FOUNDRY_REEXEC'):
                    env.pop(key,None)
            log = folder/(stage+'.log')
            peak = request = aggregate = 0
            idle = [nv.nvmlDeviceGetMemoryInfo(h).used for h in handles]
            with log.open('wb') as f:
                proc = sp.Popen(['taskset','-c','0-179' if task=='release' else ('90-179' if int(gpus[0])>=4 else '0-89'),sys.executable,'-B','-m',
                    'experiments.extension_'+task,str(folder),stage,str(time.monotonic())],
                    stdout=f,stderr=f,env=env,start_new_session=True)
                try:
                    end = time.monotonic()+480
                    while proc.poll() is None:
                        readings = [nv.nvmlDeviceGetMemoryInfo(h).used-v for h,v in zip(handles,idle)]
                        used = max(readings)/2**20
                        aggregate = max(aggregate,sum(readings)/2**20)
                        peak = max(peak,used)
                        if (folder/(stage+'.ready')).exists():
                            request = max(request,used)
                        if time.monotonic()>end:
                            raise TimeoutError(task)
                        time.sleep(.01)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:
                            proc.wait(timeout=15)
                        except sp.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL)
                            proc.wait()
            save(folder/(stage+'.memory.json'),dict(peak=peak,request=request,aggregate=aggregate))
            print(log.read_text(errors='replace')[-1600:],flush=True)
            if proc.returncode:
                raise SystemExit(proc.returncode)
            if task=='canary':
                assert inventory_of(model_archive)==json.loads((folder/'mla.json').read_text())
            if fixture:
                assert inventory_of(fixture)==json.loads((folder/'fixture.json').read_text())
            if stage!='control' and (folder/'archive').exists():
                inventory = {str(p.relative_to(folder)):sha(p) for p in (folder/'archive').rglob('*') if p.is_file()}
                if stage=='save':
                    save(folder/'archive.json',inventory)
                else:
                    assert inventory==json.loads((folder/'archive.json').read_text())
    finally:
        if 'extra' in locals():
            save(folder/'second-release.json',scheduler('claim','release',extra['id']))
        receipt = (scheduler('claim','release',lease['id']) if lease['kind']=='claim' else
                   dict(lease=lease,retained=True))
        save(folder/'release.json',receipt)
        print('retained' if receipt.get('retained') else 'released',lease['id'],flush=True)
        after = stamp()
        save(folder/'after.json',after)
        assert before==after


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4:])
