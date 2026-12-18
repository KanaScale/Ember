"""Acquire one idle h20 rank, check the source identity, run fresh processes, release."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def scheduler(*args):
    env = os.environ.copy()
    env.pop('PYTHONPATH',None)
    return json.loads(sp.check_output(['scheduler',*args],env=env))


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1<<20), b''):
            h.update(block)
        return h.hexdigest()


def source():
    git = lambda *args: sp.check_output(['git',*args]).decode()
    return dict(commit=git('rev-parse','HEAD').strip(), status=git('status','--short'),
                files={str(p):sha(p) for p in sorted(Path('ember').rglob('*.py'))+
                       [Path(__file__), Path('experiments/text_checkpoint.py'),
                        Path('experiments/dynamic_checkpoint.py'), Path('experiments/dynamic_reference.py')]})


def run(root, task, mode, gpu, handle):
    import pynvml as nv
    rt = Path('experiments/runs/restore-native-pipeline-20261204/runtime-v4').resolve()
    folder = root/task
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='4',
        PYTHONPATH=str(Path.cwd())+':'+str(rt), LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
        LD_PRELOAD=str(rt/'foundry/libcuda_hook.so'), FOUNDRY_MODE=mode, EMBER_FOUNDRY_REEXEC='1',
        PYTHONDONTWRITEBYTECODE='1', FOUNDRY_PER_GRAPH_READY='1', FOUNDRY_EXEC_POOL_PREWARM='1',
        FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0', FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0')
    keys = ('OMP_NUM_THREADS','CUDA_VISIBLE_DEVICES','LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH','FOUNDRY_MODE')
    save(folder/(mode+'.env.json'),{k:env[k] for k in keys})
    print(task,mode,flush=True)
    idle = nv.nvmlDeviceGetMemoryInfo(handle).used/2**20
    peak = startup = 0
    with (folder/(mode+'.log')).open('wb') as f:
        proc = sp.Popen(['taskset','-c','123-130',sys.executable,'-B','-m','experiments.text_checkpoint',
                         str(root), task, mode, str(time.monotonic())], env=env, stdout=f, stderr=f)
        try:
            deadline = time.monotonic()+240
            while proc.poll() is None:
                used = nv.nvmlDeviceGetMemoryInfo(handle).used/2**20-idle
                if (folder/(mode+'.ready')).exists():
                    peak = max(peak, used)
                else:
                    startup = max(startup, used)
                if time.monotonic() > deadline:
                    raise TimeoutError(task)
                time.sleep(.01)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    save(folder/(mode+'.memory.json'),dict(startup=startup, requests=peak, idle_mib=idle))
    if proc.returncode:
        print((folder/(mode+'.log')).read_text(errors='replace')[-1450:],flush=True)
        return False
    print((folder/(mode+'.log')).read_text(errors='replace')[-490:],flush=True)
    return True


def main(root, tasks):
    import pynvml as nv
    nv.nvmlInit()
    root.mkdir(exist_ok=False)
    before = source()
    save(root/'before.json', before)
    (root/'changes.patch').write_bytes(sp.check_output(['git','diff','--binary']))
    for task in tasks:
        (root/task).mkdir()
    d = scheduler('status')
    m = d['monitor']
    assert m['fresh'] and not m['error']
    candidates = [g for g in '4567' if g in d['available_gpu_ids'] and not m['processes'][g]
                  and int(sp.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.used',
                                           '--format=csv,noheader,nounits'])) < 8]
    if not candidates:
        raise RuntimeError('no available idle GPU')
    gpu = candidates[0]
    handle = nv.nvmlDeviceGetHandleByIndex(int(gpu))
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP,stop)
    signal.signal(signal.SIGTERM,stop)
    lease = scheduler('claim','acquire','--gpus',gpu)['lease']
    failed = []
    try:
        print(lease,flush=True)
        save(root/'lease.json',lease)
        assert lease['active_gpu_ids']==[gpu]
        if 'hybrid' in tasks and os.environ.get('EMBER_COMPARE_HYBRID'):
            old = Path(os.environ['EMBER_COMPARE_HYBRID']).resolve()
            ref = root/'control'/'hybrid'
            ref.mkdir(parents=True)
            (ref/'archive').symlink_to(old/'archive', target_is_directory=True)
            (ref/'save.json').write_bytes((old/'save.json').read_bytes())
            if not run(root/'control','hybrid','load',gpu,handle):
                raise RuntimeError('hybrid control failed')
        for task in tasks:
            for mode in ('save','load'):
                if not run(root,task,mode,gpu,handle):
                    failed.append(task)
                    break
                if mode=='save':
                    save(root/task/'archive-hashes.json',{p.name:sha(p) for p in
                        (root/task/'archive').iterdir() if p.is_file()})
    finally:
        release = scheduler('claim','release',lease['id'])
        save(root/'release.json',release)
        print('released',lease['id'],flush=True)
        after = source()
        save(root/'after.json',after)
        assert before == after
    if failed:
        raise RuntimeError('failed tasks: '+str(failed))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2:])
