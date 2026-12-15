"""Compare direct asynchronous text generation on h20. No GPU import in the parent.

See docs/experiments/2026-12-14-startup-fairness.md for the run order and controls.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

clock = time.perf_counter_ns
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'experiments/runs'
OUT = RUNS/'startup-fairness-20261214'
TP4 = RUNS/'default-buckets-20261214/default'
TP2 = RUNS/'capabilities-20261213/tp2-verified'
ARMS = ('E','E-wait','E-serial','E2','E2-serial','S','S-lite','S-decode',
        'N','C','V','V-lite','E-base','save-base')


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,default=str)+'\n')


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def record(times, total):
    if total > len(times):
        times.extend([clock()]*(total-len(times)))


async def child(folder, *, runtime=None):
    marks = {'entry':clock()}
    spec = read(folder/'spec.json')
    arm = spec['arm']
    engine = None
    lite = arm.endswith('-lite')
    is_ember = arm.startswith('E')
    marks['import_begin'] = clock()
    if is_ember:
        from ember.distributed.config import ParallelConfig
        from ember.distributed.engine import DistributedEngine
    elif arm.startswith('V'):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.sampling_params import SamplingParams, RequestOutputKind
    else:
        from sglang.srt.entrypoints.engine import Engine
        from sglang.srt.server_args import prepare_server_args
    marks['imports'] = clock()
    if lite:
        from tokenizers import Tokenizer
        codec = Tokenizer.from_file(str(Path(spec['model'])/'tokenizer.json'))
    marks['codec'] = clock()
    try:
        if is_ember:
            cfg = ParallelConfig(**read(folder/'config.json'))
            marks['construct'] = clock()
            engine = DistributedEngine(cfg) if runtime is None else runtime.load(cfg)
            engine.tokenizer.eos_token_id = None
            assert not engine.stop_tokens.resolve(None)
        elif arm.startswith('V'):
            args = AsyncEngineArgs(**spec['kwargs'])
            marks['construct'] = clock()
            engine = AsyncLLM.from_engine_args(args)
        else:
            args = prepare_server_args(spec['args'])
            marks['construct'] = clock()
            engine = Engine(server_args=args)
        marks['ready'] = clock()
        print('ENGINE READY',arm,marks,flush=True)

        async def one(i,prompt,n):
            sent = clock()
            times = []
            if is_ember:
                # Sink receives the same cumulative IDs as generate_stream; no HTTP threads.
                class Sink:
                    def put(self,values):
                        times.append(clock())
                future, = engine.submit_many([prompt],n,stream_sinks=[Sink()])
                result = await asyncio.wrap_future(future)
                ids = result['token_ids']
                text = result['text']
            elif arm.startswith('V'):
                data = {'prompt_token_ids':codec.encode(prompt).ids} if lite else prompt
                sampling = SamplingParams(temperature=0,ignore_eos=True,max_tokens=n,
                                          detokenize=not lite,output_kind=RequestOutputKind.DELTA)
                ids,parts = [],[]
                async for result in engine.generate(data,sampling,str(i)):
                    for item in result.outputs:
                        ids.extend(item.token_ids)
                        record(times,len(ids))
                        parts.append(item.text)
                text = codec.decode(ids) if lite else ''.join(parts)
            else:
                inputs = {'input_ids':codec.encode(prompt).ids} if lite else {'prompt':prompt}
                gen = await engine.async_generate(**inputs,stream=True,
                    sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=n))
                delta = getattr(engine.tokenizer_manager,'incremental_streaming_output',False)
                ids,parts = [],[]
                async for item in gen:
                    if delta:
                        ids.extend(item['output_ids'])
                        parts.append(item.get('text',''))
                    else:
                        ids = item['output_ids']
                    record(times,len(ids))
                text = codec.decode(ids) if lite else (''.join(parts) if delta else item['text'])
            done = clock()
            if len(ids)!=n or len(times)!=n:
                raise ValueError((i,len(ids),len(times),n))
            return dict(index=i,token_ids=ids,times=times,text=text,sent=sent,done=done)

        prompts = read(folder/'prompts.json')
        first = await one(0,prompts[0],32)
        write(folder/'first.json',first)
        print('FIRST',first['times'][0],first['done'],repr(first['text'][:45]),flush=True)
        warm = await asyncio.gather(*(one(i,prompts[i],32) for i in range(1,5)))
        slots = asyncio.Semaphore(spec['concurrency'])
        async def long(i):
            async with slots:
                return await one(i,prompts[i],1024)
        print('LONG',len(prompts)-5,flush=True)
        rows = await asyncio.gather(*(long(i) for i in range(5,len(prompts))))
        write(folder/'events.json',[first,*warm,*rows])
    finally:
        write(folder/'marks.json',marks)
        if engine is not None:
            if is_ember:
                if runtime is None:
                    engine.close()
                else:
                    begin = clock()
                    parked = runtime.unload()
                    write(folder/'park.json', dict(begin=begin, end=clock(), ranks=parked))
                write(folder/'engine.json',engine.profile_report()['execution'])
            else:
                engine.shutdown()


def summarize(rows, start, ready, concurrency):
    assert len(rows)==5+concurrency*2
    assert all(x['index']==i and ready<=x['sent']<=x['times'][0]<=x['times'][-1]<=x['done']
               and len(x['times'])==len(x['token_ids'])==(32 if i<5 else 1024)
               and x['times']==sorted(x['times']) for i,x in enumerate(rows))
    long = rows[5:]
    ticks = sorted(t for r in long for t in r['times'])
    lo,hi = ticks[len(ticks)//4-1], ticks[3*len(ticks)//4-1]
    assert hi>lo
    begin,finish = min(r['sent'] for r in long),max(r['done'] for r in long)
    return dict(ready=(ready-start)/1e9,first=(rows[0]['times'][0]-start)/1e9,
                done=(rows[0]['done']-start)/1e9,steady_tokens=len(ticks)//2,
                steady_tps=len(ticks)*.5e9/(hi-lo),steady_seconds=(hi-lo)/1e9,
                inflight=sum(max(0,min(r['done'],hi)-max(r['sent'],lo)) for r in long)/(hi-lo),
                batch_tps=len(ticks)*1e9/(finish-begin),
                steps=min(len(set(r['times'])) for r in long),begin=begin,end=finish)


def gpu_times(samples,start,ready):
    rows = [m for m in samples if start<=m['perf_ns']<=ready]
    assert rows
    stable = rows[-1]['devices']
    assert all(x['compute_pids'] for x in stable.values())
    seen = [next(r['perf_ns'] for r in rows if set(r['devices'][g]['compute_pids']).intersection(device['compute_pids']))
            for g,device in stable.items()]
    return dict(first_gpu=(min(seen)-start)/1e9,all_gpu=(max(seen)-start)/1e9,
                max_sample_gap_ms=max(b['perf_ns']-a['perf_ns'] for a,b in zip(rows,rows[1:]))/1e6)

def prepare(folder,arm,claim):
    from experiments import external_startup as bench
    from experiments.external_startup import kv,init
    small = arm.startswith('E2')
    gpu = [4,5] if small else [4,5,6,7]
    kv.GPUS = gpu
    profile = TP2 if small else TP4
    spec = dict(arm=arm,model=str(bench.MODEL),concurrency=32 if small else 64)
    files = [Path(__file__),Path(bench.__file__),Path(init.__file__),bench.BASE/'shards.sha256',
             bench.MODEL/'tokenizer.json',profile/'evidence/tokens.json']
    arch = None
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port = s.getsockname()[1]
    if arm.startswith('E') or arm=='save-base':
        previous = read(profile/'command.json')
        flags = previous['env']
        cfg = read(profile/'config.json')
        for k in ('EMBER_MIXED_PROFILE','EMBER_PROFILE_DECODE_ROWS'):
            flags.pop(k,None)
        exe = previous['argv'][0]
        if not small:
            cfg.pop('load_kv_groups',None)
            cfg['load_device_memory_budget_mib'] = 32008
        if arm in ('E-base','save-base'):
            cfg['archive'] = str(OUT/'archive-base')
            if arm=='save-base':
                cfg['mode']='save'
                cfg.pop('load_device_memory_budget_mib')
            for k in ('NONFUSED_INIT_PLAN','PREFILL_INIT_PLAN','WEIGHT_TRANSFER_LIBRARY',
                      'WEIGHT_TRANSFER_OVERLAP','WEIGHT_ON_STORAGE','WEIGHT_INDEX',
                      'PREFILL_AOT','FLASHINFER_AOT'):
                flags.pop('EMBER_'+k,None)
        if arm.endswith('serial') or arm=='E-base':
            flags.update(EMBER_TOKENIZER_OVERLAP='0',EMBER_STUDY_SERIAL='1')
        if arm.endswith('serial') or arm=='E-wait':
            flags['EMBER_STUDY_WAIT']='1'
        if 'EMBER_WEIGHT_TRANSFER_LIBRARY' in flags:
            files.append(Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']))
        write(folder/'config.json',cfg)
        arch = Path(cfg['archive'])
        files.extend([folder/'config.json',ROOT/'experiments/runtime_startup_pipeline_gpu.py'])
    else:
        tag = dict(S='A',N='N',C='C',V='V')[arm[0]]
        args = argparse.Namespace(arm=tag,archive='c2',save=False,claim=claim,
                                  tokens=196608 if tag=='A' else 163840,fraction=.315)
        original,_,arch,extra = bench.setup(args,folder,port)
        flags = read(folder/'command.json')['env']
        exe = original[0]
        files.extend(extra)
        lib = Path(exe).parents[1]/'lib/python3.12/site-packages'
        if arm.startswith('V'):
            spec['kwargs']=dict(model=spec['model'],tensor_parallel_size=4,dtype='bfloat16',
                max_model_len=4096,max_num_seqs=64,max_num_batched_tokens=2048,
                gpu_memory_utilization=.315,seed=0,skip_tokenizer_init=arm.endswith('lite'))
            flags['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
            files.extend([lib/'vllm/v1/engine/async_llm.py',lib/'vllm/v1/core/sched/scheduler.py'])
        else:
            spec['args'] = original[3:]
            if arm=='S-lite':
                spec['args']+=['--skip-tokenizer-init']
            if arm=='S-decode':
                spec['args']+=['--cuda-graph-backend-prefill','disabled']
            files.append((lib if tag=='A' else bench.UP)/'sglang/srt/entrypoints/engine.py')
            if arm=='C':
                files.append(folder/'foundry.toml')
    assert flags['CUDA_VISIBLE_DEVICES']==','.join(map(str,gpu))
    prompts = [init.FIRST,*init.FOUR]+[json.loads(s)['texts'][0] for s in
             (kv.FIXTURE/'prepared/long_c64.jsonl').read_text().splitlines()][:spec['concurrency']*2]
    ref = {x['prompt_sha256']:x for x in read(profile/'evidence/tokens.json')}
    expected = [ref[digest(t)] for t in prompts]
    write(folder/'prompts.json',prompts)
    write(folder/'spec.json',spec)
    cmd = [exe,'-B',str(Path(__file__).resolve()),'--child',str(folder)]
    if arm=='save-base':
        cmd = [exe,'-B','-m','experiments.runtime_startup_pipeline_gpu','--child',
               str(folder/'config.json'),str(folder)]
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_','VLLM_'))
           and k not in ('PYTHONPATH','LD_PRELOAD','LD_LIBRARY_PATH')}
    env.update(flags)
    write(folder/'command.json',dict(argv=cmd,env=flags,cpu=sorted(os.sched_getaffinity(0))))
    files.extend([folder/f for f in ('spec.json','command.json','prompts.json')])
    return cmd,env,arch,files,expected,spec


def run(name,arm,claim, *, cache_probe=None):
    from experiments import external_startup as bench
    from experiments.external_startup import kv,init,MemorySampler
    assert Path.cwd()==ROOT==Path('/home/kanascale/Ember') and Path(name).name==name
    folder=OUT/name
    folder.mkdir()
    cmd,env,arch,files,ref,spec=prepare(folder,arm,claim)
    save = arm=='save-base'
    if arch:
        assert arch.is_dir()!=save
    def identity():
        stamp=kv.identity(bench.MODEL)
        stamp['sha256'].update({str(p):kv.digest(p) for p in files})
        if arch:
            stamp['archive']=init.inventory(arch)
        return stamp
    before=identity()
    write(folder/'before.json',before)
    (folder/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    dep = 'import importlib.metadata as m,json;print(json.dumps({d.name:d.version for d in m.distributions()}))'
    versions=json.loads(subprocess.check_output([cmd[0],'-B','-c',dep],env=env))
    write(folder/'versions.json',versions)
    if arm.startswith('S'):
        assert versions['sglang']=='1.0.0'
    if arm.startswith('V'):
        assert versions['vllm']=='0.35.0'
    if cache_probe is None:
        cache=init.resident(dict(model=bench.MODEL))
        if not cache['all_resident']:
            cache=bench.cache(False)
    else:
        cache = cache_probe(bench.MODEL)
    write(folder/'cache.json',cache)
    write(folder/'allocation.json',kv.verify_lease(claim,kv.GPUS))
    assert not kv.gpu_processes(kv.GPUS)
    sampler=MemorySampler(kv.GPUS)
    proc=None
    sampler.start()
    try:
        with (folder/'server.log').open('w') as log:
            start=clock()
            proc=subprocess.Popen(cmd,env=env,start_new_session=True,stdout=log,stderr=log)
            write(folder/'clock.json',dict(start=start))
            code=proc.wait(timeout=390)
            finish=clock()
    finally:
        try:
            sampler.stop(folder/'memory.jsonl')
        finally:
            if proc and proc.poll() is None:
                kv.stop_server(proc,kv.GPUS)
        after=identity()
        write(folder/'after.json',after)
        if save:
            before['archive']=after['archive']
        remaining=kv.gpu_processes(kv.GPUS)
        write(folder/'cleanup.json',dict(remaining=remaining,errors=sampler.errors))
        assert before==after and not remaining and not sampler.errors
    if code:
        raise RuntimeError((folder/'server.log').read_text(errors='replace')[-1300:])
    def peak(left,right):
        return max(d['used_bytes'] for r in sampler.rows if left<=r['perf_ns']<=right
                   for d in r['devices'].values())/2**20
    if save:
        report=read(folder/'summary.json')
        assert report['passed'] and len(report['graph_checks'])==read(folder/'config.json')['world_size']
        cost=dict(seconds=(finish-start)/1e9,peak_mib=peak(start,finish),
                  archive_bytes=sum(f.stat().st_size for f in arch.rglob('*') if f.is_file()))
        write(folder/'cost.json',cost)
        print(name,cost,flush=True)
        return
    marks=read(folder/'marks.json')
    rows=read(folder/'events.json')
    r=summarize(rows,start,marks['ready'],spec['concurrency'])
    r.update(gpu_times(sampler.rows,start,marks['ready']))
    r.update(arm=arm,start=start,startup_mib=peak(start,marks['ready']),request_mib=peak(r['begin'],r['end']),
             mismatches=[i for i,(a,b) in enumerate(zip(rows,ref,strict=True)) if a['token_ids']!=b['token_ids']],
             text_misses=[i for i,(a,b) in enumerate(zip(rows,ref)) if digest(a['text'])!=b['text_sha256']])
    if arm.startswith('E'):
        e=read(folder/'engine.json')
        r.update(groups=e['memory_budget']['kv_group_limit'],preemptions=e['kv_preemptions'])
        assert all(not x['cuda_capture_calls'] for x in e['rank_final'])
    if arm=='C':
        bench.verify_log('C',False,folder)
    write(folder/'summary.json',r)
    print(name,{k:round(v,3) if isinstance(v,float) else v for k,v in r.items()
                if k not in ('begin','end','start','text_misses','mismatches')},
          'id/text misses',len(r['mismatches']),len(r['text_misses']),flush=True)
    assert r['request_mib']<=(48 if spec['concurrency']==32 else 32)*1024
    assert 0 not in r['mismatches'] and 0 not in r['text_misses']


if __name__=='__main__':
    if sys.argv[1]=='--child':
        asyncio.run(child(Path(sys.argv[2])))
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        parser=argparse.ArgumentParser()
        parser.add_argument('claim')
        parser.add_argument('arm',choices=ARMS)
        parser.add_argument('name')
        a=parser.parse_args()
        run(a.name,a.arm,a.claim)
