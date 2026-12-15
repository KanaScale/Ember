"""Qwen3-32B TP4 memory controls. Run inside the canonical h20 checkout."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time

from benchmarks.memory import MemorySampler
from experiments import external_startup as bench
from experiments.external_startup import kv, init, read, write
from experiments.tp_turnover_report import tokens

PROFILE = kv.RUNS/'capabilities-20261213/tp-verified'
SAVE = kv.RUNS/'startup-integration-20261213/tp-save'
BASE = kv.RUNS/'memory-attribution-20261213'
LAYOUTS = ('attention','blas','graphs','weights','activations')
MIB = 2**20


def profile(layout, saving, fixed):
    cfg = read(PROFILE/'config.json')
    if layout in LAYOUTS:
        cfg['archive'] = str(BASE/('archive-'+layout))
    if layout=='weights':
        cfg['weight_packing'] = False
    elif layout!='full':
        cfg['memory_isolation'] = layout
    if layout=='activations':
        # 385 distinct outputs per stream need more headroom even without KV.
        cfg['device_memory_budget_mib'] = 40*1024
    if saving:
        cfg.pop('load_device_memory_budget_mib')
        cfg['mode'] = 'save'
    else:
        cfg['load_device_memory_budget_mib'] = 40*1024-764 if fixed else 23812
        if fixed:
            cfg['load_kv_groups'] = fixed
    command = read((SAVE if saving else PROFILE)/'command.json')
    flags = command['env']
    flags['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
    if kv.GPUS[0]==0:
        cache = kv.RUNS/'distributed-load-20261212-post/cache0'
        for key,folder in dict(TORCH_EXTENSIONS_DIR='.cache/torch_extensions',
                TRITON_CACHE_DIR='.triton/cache',CUDA_CACHE_PATH='.nv/ComputeCache',
                TORCHINDUCTOR_CACHE_DIR='inductor').items():
            flags[key] = str(cache/folder)
    return cfg, command


def save(path,layout,claim,*,prepared=None,sources=()):
    cfg,command = prepared or profile(layout,True,0)
    archive = Path(cfg['archive'])
    assert (prepared or layout in LAYOUTS) and not archive.exists()
    return run_child(path,claim,cfg,command,sources)


def run_child(path,claim,cfg,command,sources):
    cost = run_process(path,claim,cfg,command,sources)
    archive = Path(cfg['archive'])
    result, ref = read(path/'summary.json'),read(SAVE/'summary.json')
    assert result['passed'] and len(result['graph_checks'])==4
    assert all(result[k]==ref[k] for k in ('tokens','first_tokens'))
    write(path/'archive.json',init.inventory(archive))
    cost['bytes'] = sum(f.stat().st_size for f in archive.rglob('*') if f.is_file())
    write(path/'cost.json',cost)
    print(cfg['mode'],archive.name,cost,flush=True)


def run_process(path,claim,cfg,command,sources):
    archive = Path(cfg['archive'])
    path.mkdir()
    write(path/'config.json',cfg)
    cmd = command['argv'][:-2]+[str(path/'config.json'),str(path)]
    flags = command['env']
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('PYTHONPATH','LD_PRELOAD','LD_LIBRARY_PATH')}
    env.update(flags,EMBER_EXPERIMENT_GPUS=flags['CUDA_VISIBLE_DEVICES'])
    write(path/'command.json',dict(argv=cmd,env=flags,cpu=sorted(os.sched_getaffinity(0))))
    def identity():
        stamp = kv.identity(bench.MODEL)
        if cfg['mode']=='load':
            stamp['archive'] = init.inventory(archive)
        for f in (Path(__file__),Path(bench.__file__),path/'config.json',path/'command.json',*sources,
                  kv.ROOT/'experiments/runtime_startup_pipeline_gpu.py',kv.BLAS,
                  Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']),bench.BASE/'shards.sha256'):
            stamp['sha256'][str(f)] = kv.digest(f)
        return stamp
    before = identity()
    write(path/'before.json',before)
    (path/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    write(path/'allocation.json',kv.verify_lease(claim,kv.GPUS))
    assert not kv.gpu_processes(kv.GPUS)
    sampler = MemorySampler(kv.GPUS)
    sampler.start()
    proc = None
    try:
        with (path/'server.log').open('w') as log:
            start = time.perf_counter()
            proc = subprocess.Popen(cmd,stdout=log,stderr=log,env=env,start_new_session=True)
            assert proc.wait(timeout=360)==0, (path/'server.log').read_text(errors='replace')[-1400:]
            seconds = time.perf_counter()-start
    finally:
        try:
            sampler.stop(path/'memory.jsonl')
        finally:
            if proc and proc.poll() is None:
                kv.stop_server(proc,kv.GPUS)
        remaining = kv.gpu_processes(kv.GPUS)
        write(path/'cleanup.json',dict(remaining=remaining,errors=sampler.errors))
        after = identity()
        write(path/'after.json',after)
        assert before==after and not remaining and not sampler.errors
    return dict(seconds=seconds,
                peak_mib=max(d['used_bytes'] for row in sampler.rows for d in row['devices'].values())/MIB)


def load(path,layout,claim,fixed,*,prepared=None,sources=(),limit_mib=None,stagger_ms=0):
    cfg,command = prepared or profile(layout,False,fixed)
    spec = path.parent/('profile-'+path.name)
    spec.mkdir()
    write(spec/'command.json',command)
    write(spec/'config.json',cfg)
    bench.run(argparse.Namespace(arm='F',claim=claim,name=path,save=False,check=False,cold=False,
                                   probe=False,ember_profile=spec,measure_residency=True,stagger_ms=stagger_ms,
                                 evidence_sources=[Path(__file__),path/'command.json',*sources]))
    result = read(path/'summary.json')
    assert read(path/'config.json')==cfg
    assert result['first_matches'] and result['four_matches']==4 and result['reference_matches']==128
    assert tokens(path)==tokens(PROFILE) and result['min_updates']==1024
    execution = read(path/'evidence/final.json')['execution']
    group_count = execution['memory_budget']['kv_group_limit']
    assert not fixed or group_count==fixed
    assert result['request_mib'] <= (limit_mib if limit_mib is not None else (40960 if fixed else 24576))
    idle = read(path/'evidence/residency.json')
    expected = group_count if layout=='kv' else 1
    assert all(r['kv_residency']['resident_bytes']==expected*32*MIB for r in idle['after'])
    assert all(r['kv_residency']['peak_resident_bytes']==group_count*32*MIB for r in idle['before'])
    print('VERIFIED',path.name,group_count,result['steady_tps'],result['batch_tps'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('action', choices=['save','load'])
    parser.add_argument('layout', choices=LAYOUTS+('full','kv'))
    parser.add_argument('name')
    parser.add_argument('--fixed',type=int,default=0)
    args = parser.parse_args()
    kv.GPUS = [int(g) for g in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
    assert kv.GPUS in ([0,1,2,3],[4,5,6,7])
    assert os.sched_getaffinity(0)==set(range(90) if not kv.GPUS[0] else range(90,180))
    assert Path.cwd()==kv.ROOT and BASE.is_absolute() and Path(args.name).name==args.name
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(540)
    path = BASE/args.name
    if args.action=='save':
        save(path,args.layout,args.claim)
    else:
        load(path,args.layout,args.claim,args.fixed)


if __name__=='__main__':
    main()
