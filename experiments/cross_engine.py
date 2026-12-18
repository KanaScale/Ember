"""Five direct engines on h20. From the server checkout run with -m experiments.cross_engine.
Use CPU 90-179 and set J to the new experiment directory under experiments/runs.
Existing Ember and S/V/C paths use feature_validation and startup_fairness unchanged.
"""
import json
import shutil
import time
from experiments.startup_fairness import read,write,clock
from experiments import startup_fairness as fair
from experiments.text_allocation import scheduler,save
from pathlib import Path
import os,subprocess as sp,sys,signal
os.environ.pop('PYTHONPATH',None)
root=Path(os.environ['J'])
fair.OUT=root
g=list('4567')
def stop(*a):raise KeyboardInterrupt

def run(arm,name,func):
 d=scheduler('status')
 m=d['monitor']
 assert m['fresh'] and not m['error'] and set(g)<=set(d['available_gpu_ids'])
 assert all(not m['processes'][k] and int(sp.check_output(['nvidia-smi','-i',k,'--query-gpu=memory.used','--format=csv,noheader,nounits']))<8 for k in g)
 assert not (root/name).exists()
 lease=scheduler('claim','acquire','--gpus',*g)['lease']
 try:
  print(name,lease,flush=True)
  assert set(g)<=set(lease['active_gpu_ids'])
  save(root/(name+'.lease.json'),lease)
  func(name,arm,lease['id'])
 finally:
  r=scheduler('claim','release',lease['id'])
  save(root/(name+'.release.json'),r)
  print('released',lease['id'],flush=True)
  time.sleep(8)

def vparams(model,toml):
    return dict(model=str(model),dtype='bfloat16',tensor_parallel_size=4,seed=0,max_model_len=4096,
        max_num_seqs=64,max_num_batched_tokens=2048,gpu_memory_utilization=.305,
        disable_custom_all_reduce=True,enable_prefix_caching=False,
        attention_config={'backend':'FLASH_ATTN'},
        compilation_config=dict(graph_extension_config_path=str(toml),
            cudagraph_mode='FULL_DECODE_ONLY',cudagraph_num_of_warmups=0,
            cudagraph_capture_sizes=[1,2,4,8,16,32,64],pass_config={'fuse_allreduce_rms':False}))

HOME=Path.home()
VLLM=HOME/'foundry-vllm/vllm'
FOUNDRY=HOME/'foundry-vllm-next/pr_exact_20261118/foundry'
PYTHON=HOME/'envs/foundry-vllm/bin/python'

def foundry(name,arm,claim):
    from experiments.external_startup import kv,init,MemorySampler,MODEL
    kv.GPUS=list(range(4,8))
    out=root/name
    out.mkdir()
    mode='load' if arm=='load' else 'save'
    base=root/os.getenv('VF_BASE','vftp')
    arch=base/('first' if arm=='profile' else 'archive')
    if mode=='save':
        arch.mkdir(parents=True)
        if arm=='save':
            seed=base/'first/warmup_state.json'
            shutil.copyfile(seed,arch/seed.name)
    else:
        assert (arch/'warmup_state.json').is_file()
    # vLLM hashes graph_extension_config_path. Keep that path stable across
    # passes and retain the exact contents with each run for provenance.
    toml=base/'active.toml'
    template=FOUNDRY/f'recipe/vllm/foundry_{mode}.toml'
    toml.write_text(template.read_text().replace('"foundry_archive"',json.dumps(str(arch))))
    assert str(arch) in toml.read_text()
    shutil.copyfile(toml,out/'foundry.toml')
    kwargs=vparams(MODEL,toml)
    spec=dict(arm='VF',model=str(MODEL),concurrency=64,kwargs=kwargs)
    write(out/'spec.json',spec)
    prompts=read(root/'V-run/prompts.json')
    write(out/'prompts.json',prompts if mode=='load' else prompts[:5])
    flags=dict(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=f'{VLLM}:{FOUNDRY}/python',VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_USE_V2_MODEL_RUNNER='0',VLLM_ALLREDUCE_USE_SYMM_MEM='1',NCCL_CUMEM_ENABLE='0',
        NCCL_NVLS_ENABLE='0',VLLM_CACHE_ROOT=str(base/'cache'))
    if mode=='load':
        flags['FOUNDRY_LOAD_ALLOW_COMPILE']='1'
    env={k:v for k,v in os.environ.items() if not k.startswith(('VLLM_','EMBER_','SGLANG_','FOUNDRY_'))
         and k not in ('PYTHONPATH','LD_LIBRARY_PATH','LD_PRELOAD')}
    env.update(flags)
    cmd=[str(PYTHON),'-B',fair.__file__,'--child',str(out)]
    write(out/'command.json',dict(argv=cmd,env=flags,cpu=sorted(os.sched_getaffinity(0))))
    dep='import importlib.metadata as m,json;print(json.dumps({d.name:d.version for d in m.distributions()}))'
    write(out/'versions.json',json.loads(sp.check_output([PYTHON,'-B','-c',dep],env=env)))
    def identity():
        info=kv.identity(MODEL)
        info['vllm']=sp.check_output(['git','-C',VLLM,'rev-parse','HEAD'],text=True).strip()
        info['vllm_status']=sp.check_output(['git','-C',VLLM,'status','--porcelain'],text=True)
        assert info['vllm_status'].strip()=='M vllm/compilation/decorators.py'
        info['vllm_patch']=sp.check_output(['git','-C',VLLM,'diff'],text=True)
        assert 'FOUNDRY_LOAD_ALLOW_COMPILE' in info['vllm_patch']
        files=[Path(__file__),Path(fair.__file__),toml,out/'command.json',out/'spec.json',out/'prompts.json',
               MODEL/'tokenizer.json',VLLM/'vllm/v1/engine/async_llm.py',VLLM/'vllm/v1/worker/gpu_model_runner.py',
               VLLM/'vllm/compilation/decorators.py',*sorted((VLLM/'vllm').glob('*.so'))]
        info['sha256'].update({str(f):kv.digest(f) for f in files})
        info['runtime']={str(f):kv.digest(f) for f in (FOUNDRY/'python/foundry').rglob('*') if f.suffix in ('.py','.so')}
        info['archive']=init.inventory(arch)
        return info
    before=identity()
    write(out/'before.json',before)
    (out/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    from experiments.external_startup import cache
    resident=init.resident(dict(model=MODEL))
    write(out/'cache.json',resident if resident['all_resident'] else cache(False))
    write(out/'allocation.json',kv.verify_lease(claim,kv.GPUS))
    assert not kv.gpu_processes(kv.GPUS)
    sampler=MemorySampler(kv.GPUS)
    sampler.start()
    proc=None
    try:
        with (out/'server.log').open('w') as log:
            start=clock()
            proc=sp.Popen(cmd,env=env,start_new_session=True,stdout=log,stderr=log)
            write(out/'clock.json',dict(start=start,pid=proc.pid))
            code=proc.wait(timeout=540)
            finish=clock()
    finally:
        if proc and proc.poll() is None:
            kv.stop_server(proc,kv.GPUS)
        sampler.stop(out/'memory.jsonl')
        remaining=kv.gpu_processes(kv.GPUS)
        write(out/'cleanup.json',dict(remaining=remaining,errors=sampler.errors))
        after=identity()
        write(out/'after.json',after)
        if mode=='save':
            before['archive']=after['archive']
        assert before==after and not remaining and not sampler.errors
    if code:
        raise RuntimeError((out/'server.log').read_text(errors='replace')[-1300:])
    def peak(a,b):
        return max(d['used_bytes'] for r in sampler.rows if a<=r['perf_ns']<=b
                   for d in r['devices'].values())/2**20
    ready=read(out/'marks.json')['ready']
    rows=read(out/'events.json')
    log=(out/'server.log').read_text(errors='replace')
    r=dict(ready=(ready-start)/1e9,wall=(finish-start)/1e9,peak_mib=peak(start,finish),
           startup_mib=peak(start,ready),mode=mode)
    if mode=='load':
        r.update(fair.summarize(rows,start,ready,64))
        r['request_mib']=peak(r['begin'],r['end'])
        r['rank_loads']=log.count('[foundry] LOAD: loading CUDA modules')
    write(out/'summary.json',r)
    print(name,r,flush=True)
    assert (arch/'warmup_state.json').exists()
    if arm!='profile':
        assert 'skipping KV profiling' in log
    if mode=='load':
        assert r['rank_loads']==4
        assert r['request_mib']<=32768

if __name__=='__main__':
    signal.signal(signal.SIGHUP,stop)
    signal.signal(signal.SIGTERM,stop)
    root.mkdir(exist_ok=True)
    for arm in sys.argv[1:]:
        if arm in ('V','S','C'):
            run(arm,arm+'-run',fair.run)
        else:
            assert arm in ('profile','save','load')
            run(arm,os.getenv('VF_TAG','vftp')+'-'+arm,foundry)
