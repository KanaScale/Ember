"""TP4 startup analysis. Driver calibration only, no model or GPU services."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'experiments/runs'
ARCH = RUNS / 'default-buckets-20261214/archive'
SOURCE = RUNS / 'startup-prime-20261214'
OUT = RUNS / 'startup-floor-20261214'
RESULT = ROOT / 'experiments/results' / OUT.name
GPUS = list(range(4))
SLOT = 64 << 20
now = time.perf_counter


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def sizes(rank):
    version, schema, _, ops = read(ARCH / f'rank_{rank}/weight-index.json')
    assert version == 1 and schema[:2] == [rank, 4] and len(ops) == 707
    chunks = []
    for _, _, _, _, rows, width, _, pad, pair in ops:
        assert not pair and width <= SLOT
        step = SLOT // width
        chunks.extend(min(step, rows - r)*width for r in range(0, rows, step))
    assert len(chunks) == 717 and sum(chunks) == 16382076928
    return chunks


def cpu_check(rank):
    """Replay only the pure CPU plan derivation, verify it against SAVE."""
    from ember.resources.resource_plan import compile_plan
    from ember.resources.resource_schema import ResourceSpec, Requirement, OperationSpec, StorageSpec
    from ember.bindings.binding_identity import identity
    from ember.graphs.persistence import foundry_runtime_identity
    p = ARCH / f'rank_{rank}/ember.json'
    begin = now()
    record = read(p)
    parsed = now()
    assert foundry_runtime_identity() == record['runtime_identity']
    verified = now()
    desc = record['execution_resources']
    plan = desc['plan']
    specs = [ResourceSpec(**{**s,'storage': StorageSpec(**s['storage']) if s['storage'] else None})
             for s in plan['resources']]
    ops = [OperationSpec(o['id'], after=tuple(o['after']),
                         requires=tuple(Requirement(**r) for r in o['requires']))
           for o in plan['operations']]
    assert all(not o['uses'] for o in plan['operations'])
    rebuilt = now()
    obj = compile_plan(specs, ops)
    planned = now()
    digest = identity({**desc, 'plan':obj.description()})
    hashed = now()
    equal = {**desc, 'plan':obj.description()} == desc
    compared = now()
    assert equal and digest == record['compatibility']['execution_resources']
    return dict(rank=rank, json_bytes=p.stat().st_size, resources=len(specs), slots=len(plan['slots']),
                bindings=len(plan['bindings']), json_read=parsed-begin, runtime_id=verified-parsed,
                construct=rebuilt-verified, compile=planned-rebuilt, describe_hash=hashed-planned,
                describe_compare=compared-hashed, digest=digest)


def child(rank, folder):
    t = {'entry':now()}
    lib = ct.CDLL('libcuda.so.1')
    def call(fn, *args):
        code = getattr(lib, fn)(*args)
        if code:
            raise RuntimeError((rank,fn,code))
    device, ctx = ct.c_int(), ct.c_void_p()
    t['init_begin'] = now()
    call('cuInit',0)
    t['init_end'] = now()
    call('cuDeviceGet',ct.byref(device),rank)
    call('cuDevicePrimaryCtxRetain',ct.byref(ctx),device)
    t['retained'] = now()
    call('cuCtxSetCurrent',ctx)
    t['current'] = now()
    chunks = sizes(rank)
    buf, dest, stream = ct.c_void_p(), ct.c_uint64(), ct.c_void_p()
    call('cuStreamCreate',ct.byref(stream),1)
    call('cuMemAlloc_v2',ct.byref(dest),ct.c_size_t(sum(chunks)))
    call('cuMemHostAlloc',ct.byref(buf),ct.c_size_t(2*SLOT),0)
    ct.memset(buf, rank+1, SLOT)
    ct.memset(buf.value+SLOT, rank+11, SLOT)
    t['prepared'] = now()
    (folder / f'armed-{rank}').touch()
    gate = folder / 'go'
    while not gate.exists():
        if now()-t['prepared'] > 40:
            raise TimeoutError('copy barrier')
        time.sleep(.0005)
    t['copy_begin'] = now()
    offset = 0
    for i,size in enumerate(chunks):
        call('cuMemcpyHtoDAsync_v2',ct.c_uint64(dest.value+offset),
             ct.c_void_p(buf.value+(i%2)*SLOT),ct.c_size_t(size),stream)
        offset += size
    call('cuStreamSynchronize',stream)
    t['copy_end'] = now()
    # Outside timing, check the first byte of every piece and the last byte.
    byte = ct.c_ubyte()
    offset = 0
    for i,size in enumerate(chunks):
        call('cuMemcpyDtoH_v2',ct.byref(byte),ct.c_uint64(dest.value+offset),ct.c_size_t(1))
        assert byte.value == rank + 1 + (i%2)*10
        offset += size
    call('cuMemcpyDtoH_v2',ct.byref(byte),ct.c_uint64(dest.value+offset-1),ct.c_size_t(1))
    assert byte.value == rank+1
    call('cuStreamDestroy_v2',stream)
    call('cuMemFreeHost',buf)
    call('cuMemFree_v2',dest)
    call('cuCtxSetCurrent',ct.c_void_p())
    call('cuDevicePrimaryCtxRelease',device)
    write(folder/f'rank-{rank}.json',dict(rank=rank, chunks=len(chunks), bytes=offset,
                                         checked=len(chunks)+1, times=t))


def measure(lease, name):
    from experiments import kv_fixed_ablation as kv
    from experiments.load_init_ablation import run as init
    assert Path.cwd()==ROOT==Path('/home/kanascale/Ember') and Path(name).name==name
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2,3' and os.sched_getaffinity(0)==set(range(90))
    folder=OUT/name
    folder.mkdir(parents=True)
    command = read(SOURCE/'full/command.json')
    flags = command['env']
    assert flags['CUDA_VISIBLE_DEVICES']==os.environ['CUDA_VISIBLE_DEVICES']
    exe = command['argv'][0]
    env = dict(os.environ, PYTHONPATH=flags['PYTHONPATH'],LD_LIBRARY_PATH=flags['LD_LIBRARY_PATH'],
               LD_PRELOAD=str(kv.RUNTIME/'foundry/libcuda_hook.so'),FOUNDRY_MODE='load')
    def identity():
        state=kv.identity(kv.ROOT/'experiments/runs/p02-20261212/Qwen3-32B')
        state['sha256'][str(Path(__file__).resolve())]=kv.digest(Path(__file__))
        state['archive']=init.inventory(ARCH)
        return state
    before=identity()
    write(folder/'before.json',before)
    (folder/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    write(folder/'allocation.json',kv.verify_lease(lease, GPUS))
    assert not kv.gpu_processes(GPUS)
    write(folder/'setup.json',dict(lease=lease,exe=exe,cpu=sorted(os.sched_getaffinity(0)),
          env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH','LD_PRELOAD','FOUNDRY_MODE']},
          gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,pcie.link.gen.max,pcie.link.width.max','--format=csv'],text=True)))
    procs=[]
    try:
        start=now()
        for rank in GPUS:
            procs.append(subprocess.Popen([exe,'-B',str(Path(__file__).resolve()),'child',str(rank),str(folder)],env=env))
        while not all((folder/f'armed-{i}').exists() for i in GPUS):
            if any(p.poll() is not None for p in procs) or now()-start>50:
                raise RuntimeError('incomplete four-rank calibration')
            time.sleep(.001)
        (folder/'go').touch()
        for p in procs:
            assert p.wait(timeout=50)==0
        ranks=[read(folder/f'rank-{i}.json') for i in GPUS]
        values=dict(start=start,ranks=ranks)
        write(folder/'reference.json',values)
        print(json.dumps(values))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=10)
        after=identity()
        write(folder/'after.json',after)
        remaining=kv.gpu_processes(GPUS)
        write(folder/'cleanup.json',dict(remaining=remaining))
        assert not remaining and before==after


if __name__=='__main__':
    if sys.argv[1]=='child':
        child(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1]=='measure':
        measure(*sys.argv[2:])
    elif sys.argv[1]=='cpu':
        for i in GPUS:
            sizes(i)
        result=cpu_check(0)
        OUT.mkdir(parents=True,exist_ok=True)
        write(OUT/'cpu.json',result)
        print(result)
    else:
        raise ValueError(sys.argv[1])
