"""Qwen3-32B TP4 external restart controls. Run from the h20 checkout, PYTHONPATH=$PWD.
A/B stable; N/O upstream native pinned; C/D same build with Foundry; F Ember; V vLLM.
B, O and D explicitly extend SGLang's TP allowlist; never count them as upstream support.
"""
import argparse
import asyncio
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess as sp
import tempfile
import time
from urllib.request import urlopen
from urllib.error import URLError

import aiohttp
from benchmarks.memory import MemorySampler
from experiments.load_init_ablation import run as init
from experiments.load_init_ablation.steady import window
from experiments import kv_fixed_ablation as kv

ROOT = kv.ROOT
BASE = kv.RUNS/'p02-20261212'
MODEL = BASE/'Qwen3-32B'
LAB = Path('/data/nvme2/kanascale')
UP = LAB/'vendor/sglang-upstream-3e966530/python'
PRIOR = kv.RUNS/'first-use-20261212-next-steady-meta/early'
HIST = kv.RUNS/'runtime-four-metrics-official-20261210'
clock = time.perf_counter_ns
read, write = kv.read, kv.write
PINS = dict(NCCL_GRAPH_REGISTER='0', NCCL_LOCAL_REGISTER='0', NCCL_NVLS_ENABLE='0',
            NVSHMEM_DISABLE_NCCL='1', SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',
            SGLANG_MEMORY_SAVER_CUDA_GRAPH='0', SGLANG_ENABLE_METADATA_GLUE_GRAPH='0',
            SGLANG_ENABLE_GRAPH_POOL_PRECARVE='0', SGLANG_ENABLE_GRAPH_POOL_BORROW='0',
            SGLANG_ENABLE_DCP_PUSH_COMBINE='0', TORCHDYNAMO_DISABLE='1', NCCL_CUMEM_ENABLE='0')


def tp4_overlay(source, target):
    # Symlink the unmodified external package, replace one eligibility expression only.
    rel = Path('sglang/srt/model_executor/model_runner_components/startup_weight_load.py')
    old = 'options.tp_size not in (1, 2)'
    src = (source/rel).read_text()
    assert src.count(old) == 1
    patched = src.replace(old, 'options.tp_size not in (1, 2, 4)')
    if not target.exists():
        for parent in reversed(rel.parents):
            dest = target/parent
            dest.mkdir()
            if parent == Path('.'):
                continue
            for f in (source/parent).iterdir():
                if f.name != '__pycache__' and f != source/rel and f not in (source/rel).parents:
                    (dest/f.name).symlink_to(f)
        (target/rel).write_text(patched)
    assert (target/rel).read_text() == patched
    return str(target)


def setup(a, path, port):
    arm = a.arm
    flags = dict(OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1',
                 TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    arch = None
    ext = []
    if arm == 'F':
        src = read(PRIOR/'command.json')
        profile = getattr(a, 'ember_profile', PRIOR)
        flags.update(read(profile/'command.json')['env'])
        cfg = read(profile/'config.json')
        if getattr(a, 'load_budget_mib', None):
            cfg['load_device_memory_budget_mib'] = a.load_budget_mib
        for name in ('streaming_prefill_tokens', 'streaming_ttft_ms'):
            if getattr(a, name, None) is not None:
                cfg[name] = getattr(a, name)
        cfg['model'] = str(MODEL)
        if getattr(a, 'recover_backlog', False):
            cfg['recover_backlog'] = True
        if getattr(a, 'disable_turnover', False):
            cfg['optimize_turnover'] = False
        write(path/'config.json',cfg)
        arch = Path(cfg['archive'])
        cmd = list(src['argv'])
        if getattr(a, 'measure_residency', False):
            cmd.append('--measure-residency')
        start = cmd.index('--gpus') + 1
        cmd[start:start+4] = map(str, kv.GPUS)
        for key,val in [('--config',path/'config.json'),('--evidence-dir',path/'evidence'),('--allocation-id',a.claim)]:
            cmd[cmd.index(key)+1] = str(val)
        assert cfg['pack_tp_buffers'] and flags['EMBER_EARLY_MODEL_META']=='1'
        ext += [Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']),kv.BLAS]
        ext.append(path/'config.json')
    elif arm in 'VP':
        cmd = read(HIST/'vllm/command.json')['argv']
        cmd[cmd.index('--model')+1] = str(MODEL)
        cmd[cmd.index('--gpu-memory-utilization')+1] = str(a.fraction or 0.315)
        if arm=='P':
            cmd += ['--load-format','ipc_cache','--model-loader-extra-config',
                    json.dumps(dict(socket_dir=a.ipc,fallback=False))]
    else:
        stable = arm in 'AB'
        cmd = read(HIST/('sglang_final' if stable else 'sglang_foundry_final')/'command.json')['argv']
        cmd = cmd[:cmd.index('--disable-radix-cache')]
        cmd[cmd.index('--model-path')+1] = str(MODEL)
        cmd[cmd.index('--max-total-tokens')+1] = str(a.tokens or (202752 if stable else 172032))
        cmd[cmd.index('--mem-fraction-static')+1] = '0.31'
        lib = Path(cmd[0]).parents[1]/'lib/python3.12/site-packages'
        source = lib if stable else UP
        if stable:
            # SGLang 1.0.0 compares resolved dependency names to an unresolved staging dir.
            flags['SGLANG_JIT_CACHE_DIR'] = str((BASE/'jit-stable').resolve())
        ext += [source/'sglang/srt'/v for v in ['managers/scheduler.py','model_executor/model_runner_components/startup_weight_load.py','server_args.py']]
        if arm in 'BOD':
            flags['PYTHONPATH'] = tp4_overlay(source,BASE/('stable-tp4' if stable else 'upstream-tp4'))
            ext.append(Path(flags['PYTHONPATH'])/'sglang/srt/model_executor/model_runner_components/startup_weight_load.py')
            cmd += ['--startup-weight-load-mode','overlap']
        elif not stable:
            flags['PYTHONPATH'] = str(UP)
        if not stable:
            ext += [UP/'sglang/srt/utils/foundry_adapter.py',*sorted((lib/'foundry').glob('*.so'))]
            flags.update(PINS)
            cmd += ['--disable-flashinfer-autotune','--cuda-graph-backend-prefill','disabled',
                    '--disable-custom-all-reduce','--enable-torch-symm-mem']
        if arm in 'CD':
            arch = BASE/('archive-'+a.archive)
            assert not arch.exists() if a.save else arch.is_dir()
            toml = path/'foundry.toml'
            toml.write_text(f'base_addr = 0x600000000000\nregion_size = "256GB"\nworkspace_root = "{arch.resolve()}"\n')
            cmd += ['--cuda-graph-persistence','save' if a.save else 'load','--cuda-graph-persistence-config',str(toml)]
    cmd[cmd.index('--port')+1] = str(port)
    flags['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, kv.GPUS))
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('PYTHONPATH','LD_PRELOAD','LD_LIBRARY_PATH')}
    env.update(flags)
    write(path/'command.json',dict(argv=cmd,env=flags,cpu=sorted(os.sched_getaffinity(0))))
    return cmd,env,arch,ext


def cache(cold):
    for f in sorted(MODEL.glob('*.safetensors')):
        assert not f.is_symlink() and f.stat().st_nlink==1
        with f.open('rb') as h:
            if cold:
                os.fsync(h.fileno())
                os.posix_fadvise(h.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            else:
                buf=bytearray(8<<20)
                while h.readinto(buf):
                    pass
    data=init.resident(dict(model=MODEL))
    assert data['resident'] < data['size']*.005 if cold else data['all_resident'], data
    return data


async def stream(client,url,prompt,n, *, prompt_tokens=2048, arrival_ns=None):
    body=dict(model=init.MODEL,prompt=prompt,temperature=0,ignore_eos=True,max_tokens=n,stream=True,
              stream_options=dict(include_usage=True,continuous_usage_stats=True))
    sent=clock()
    chunks=[]
    pieces=[]
    finish=None
    count=0
    first=None
    headers = {'X-Ember-Arrival-Ns': str(arrival_ns)} if arrival_ns is not None else None
    async with client.post(url+'/v1/completions',json=body,headers=headers) as r:
        if r.status!=200:
            raise RuntimeError((r.status, (await r.text())[:480]))
        async for line in r.content:
            t=clock()
            if not line.startswith(b'data:'):
                continue
            raw=line[5:].strip()
            if raw==b'[DONE]':
                break
            row=json.loads(raw)
            if 'error' in row:
                raise RuntimeError(row['error'])
            for c in row.get('choices',[]):
                if c.get('text'):
                    first=first or t
                    pieces.append(c['text'])
                finish=c.get('finish_reason') or finish
            if row.get('usage'):
                usage=row['usage']
                cur=usage['completion_tokens']
                assert count<=cur<=n
                if cur>count:
                    chunks.append((t,cur))
                count=cur
        else:
            raise RuntimeError('Missing DONE')
    assert first and count==n and finish=='length', (first,count,finish)
    if n>32:
        assert usage['prompt_tokens']==prompt_tokens,usage
    return dict(sent=sent,first=first,done=t,usage=usage,counts=chunks,text=''.join(pieces))


async def batch(url,prompts,n,c,*,stagger_ms=0):
    limit=asyncio.Semaphore(c)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as client:
        if stagger_ms:
            start = clock()
            pending = iter(range(c,len(prompts)))
            rows = [None]*len(prompts)
            async def worker(i):
                await asyncio.sleep(max(0,(start+i*stagger_ms*1_000_000-clock())/1e9))
                while i is not None:
                    rows[i] = await stream(client,url,prompts[i],n)
                    i = next(pending,None)
            await asyncio.gather(*(worker(i) for i in range(min(c,len(prompts)))))
            return rows
        async def one(p):
            async with limit:
                return await stream(client,url,p,n)
        return await asyncio.gather(*(one(p) for p in prompts))


def summarize(rows):
    times=[]
    req={}
    for i,r in enumerate(rows):
        stamps=[]
        for t,num in r['counts']:
            stamps.extend([t]*(num-len(stamps)))
        assert len(stamps)==1024
        times.append(dict(prompt_sha256=i,text_sha256=i,perf_ns=stamps,token_ids=range(1024)))
        req[i]=dict(start=r['sent'],end=r['done'],text_sha256=i)
    start,end=min(r['sent'] for r in rows),max(r['done'] for r in rows)
    valid=all(len(r['counts'])>1 for r in rows)
    out=window(times,req,1024) if valid else dict(steady_tps=None)
    out.update(batch_tps=len(rows)*1024e9/(end-start),min_updates=min(len(r['counts']) for r in rows))
    for key,values in [('ttft',[(r['first']-r['sent'])/1e6 for r in rows]),
                       ('tpot',[(r['done']-r['first'])/1023e6 for r in rows])]:
        out[key+'_mean_ms']=sum(values)/len(rows)
        out[key+'_p99_ms']=sorted(values)[-2]
    return out


def verify_log(arm,save,path):
    log=(path/'server.log').read_text(errors='replace')
    if arm in 'BOD':
        for rx in ['Started checkpoint prefetching','Committed real weights after CUDA graph capture']:
            assert set(re.findall(r'TP(\d) PID\d+\].*'+rx,log))==set('0123'),rx
        assert 'Checkpoint prefetch was incomplete' not in log
    if arm in 'CD' and not save:
        loaded=re.findall(r'TP(\d) PID\d+\].*?\[Foundry\] Loaded (\d+) SGLang graphs',log)
        assert sorted(loaded)==[(str(i),'7') for i in range(4)],loaded
        assert 'cuda-graph persistence disabled' not in log
    if arm=='F':
        rs=read(path/'evidence/startup.json')['execution']['rank_startup']
        from ember.distributed.config import ParallelConfig
        expected = set(ParallelConfig(**read(path/'config.json')).decode_plan.sizes)
        assert len(rs)==4 and all(not (r['capture_calls'] or r['cuda_capture_calls']) and
            'early_model_meta' in r['stages'] and r['stages']['weight_pipeline']['native_descriptors']==707
            and set(map(int,r['graph_materialize']['bucket_restored_seconds']))==expected for r in rs)


def preload(a):
    # Account separately for the daemon, including all four idle CUDA contexts.
    kv.verify_lease(a.claim,kv.GPUS)
    assert not kv.gpu_processes(kv.GPUS)
    path=BASE/(a.name+'-daemon')
    path.mkdir()
    binary=Path(read(HIST/'vllm/command.json')['argv'][0]).with_name('vllm')
    cmd=[str(binary),'preload','--model',str(MODEL),'--tensor-parallel-size','4',
         '--dtype','bfloat16','--max-model-len','4096','--weight-cache-socket-dir',a.ipc]
    flags=dict(CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','LD_LIBRARY_PATH','LD_PRELOAD')}
    env.update(flags)
    write(path/'command.json',dict(argv=cmd,env=flags))
    log=path/'server.log'
    cache(False)
    with log.open('w') as out:
        start=clock()
        daemon=sp.Popen(cmd,env=env,stdout=out,stderr=out,start_new_session=True)
        try:
            while daemon.poll() is None and clock()-start<240e9:
                if 'Weight cache daemon READY' in log.read_text(errors='replace'):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError(log.read_text(errors='replace')[-1000:])
            ready=clock()
            sampler=MemorySampler(kv.GPUS)
            idle=sampler.sample()
            sampler.stop(path/'memory.jsonl')
            a.daemon_pids=sorted(kv.gpu_processes(kv.GPUS))
            assert len(a.daemon_pids)>=4
            stats=dict(seconds=(ready-start)/1e9,idle=idle,daemon_pids=a.daemon_pids)
            write(path/'preparation.json',stats)
            print('DAEMON',stats,flush=True)
            run(a)
            assert daemon.poll() is None
        finally:
            if daemon.poll() is None:
                kv.stop_server(daemon,kv.GPUS)
            remaining=kv.gpu_processes(kv.GPUS)
            write(path/'cleanup.json',dict(remaining=remaining))
            assert not remaining


def run(a):
    assert ROOT==Path('/home/kanascale/Ember') and a.arm in list('ABNOCDVFP')
    assert not a.save or a.arm in 'CD'
    path=BASE/a.name
    path.mkdir()
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    cmd,env,arch,ext=setup(a,path,port)
    def identity():
        stamp=kv.identity(MODEL)
        for f in [Path(__file__),BASE/'shards.sha256',*ext,*getattr(a,'evidence_sources',())]:
            stamp['sha256'][str(f)]=kv.digest(f)
        if arch:
            stamp['archive']=init.inventory(arch)
        return stamp
    def jit_state(phase):
        if a.arm in 'AB':
            cache_dir=Path(env['SGLANG_JIT_CACHE_DIR'])
            write(path/f'jit-{phase}.json',{str(f.relative_to(cache_dir)):f.stat().st_mtime_ns
                  for f in sorted(cache_dir.rglob('sgl_deps.json'))})
    jit_state('before')
    before=identity()
    write(path/'before.json',before)
    (path/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    dep='import importlib.metadata as m,json; print(json.dumps({d.name:d.version for d in m.distributions()}))'
    write(path/'versions.json',json.loads(sp.check_output([cmd[0],'-B','-c',dep],env=env)))
    if a.check:
        print(cmd)
        return
    state=kv.verify_lease(a.claim,kv.GPUS)
    write(path/'allocation.json',state)
    assert sorted(kv.gpu_processes(kv.GPUS))==getattr(a,'daemon_pids',[])
    warm=init.resident(dict(model=MODEL))
    if a.cold or not warm['all_resident']:
        warm=cache(a.cold)
    write(path/'cache.json',warm)
    ref=read(PRIOR/'http.json')
    prompts=[json.loads(line)['texts'][0] for line in (kv.FIXTURE/'prepared/long_c64.jsonl').read_text().splitlines()]
    reference=read(kv.FIXTURE/'reference-outputs.json')
    assert len(prompts)==128 and set(prompts)==set(reference)
    sampler=MemorySampler(kv.GPUS)
    sampler.start()
    proc=None
    result=dict(arm=a.arm,save=a.save,cold=a.cold)
    try:
        print('LAUNCH',a.name,warm,flush=True)
        with (path/'server.log').open('w') as log:
            blocks=resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock
            start=clock()
            proc=sp.Popen(cmd,cwd=ROOT,env=env,start_new_session=True,stdout=log,stderr=log)
            while proc.poll() is None and clock()-start<330e9:
                try:
                    with urlopen(url+'/health',timeout=2) as r:
                        if r.status==200:
                            ready=clock()
                            break
                except (URLError,TimeoutError,ConnectionError):
                    time.sleep(.005)
            else:
                raise RuntimeError((path/'server.log').read_text()[-1400:])
            first,=asyncio.run(batch(url,[init.FIRST],32,1))
            write(path/'first.json',first)
            result.update(start=start,ready=(ready-start)/1e9,content=(first['first']-start)/1e9,
                          done=(first['done']-start)/1e9,first_matches=first['text']==ref['first']['text'],
                          ttft_ms=(first['first']-first['sent'])/1e6)
            print('FIRST',result,flush=True)
            write(path/'summary.json',result)
            assert result['first_matches'],(first['text'],ref['first']['text'])
            verify_log(a.arm,a.save,path)
            if a.cold and a.arm in 'ABNOCD':
                # SGLang can terminate scheduler ranks before the parent collects
                # their rusage. Read each live rank once, outside the timed request.
                raw=(path/'server.log').read_text(errors='replace')
                ranks=dict(re.findall(r' TP([0123]) PID(\d+)\]',raw))
                assert len(ranks)==4
                io={}
                for rank,pid in ranks.items():
                    f=Path('/proc')/pid
                    assert 'sglang' in (f/'comm').read_text()
                    io[rank]=int(re.search(r'read_bytes: (\d+)',(f/'io').read_text())[1])
                write(path/'proc-io.json',dict(rank_pids=ranks,rank_read_bytes=io,
                      read_bytes=sum(io.values()),resident_after_ready=init.resident(dict(model=MODEL))['resident']))
            if not (a.save or a.probe):
                four=init.http.four_requests(url,init.MODEL,init.FOUR)
                write(path/'four.json',four)
                result['four_matches']=sum(r['text']==b['text'] for r,b in zip(four['requests'],ref['four']['requests']))
                peer = getattr(a, 'peer', None)
                if peer:
                    assert result['first_matches'] and result['four_matches'] == 4
                    (path/'warm.ready').touch()
                    deadline = time.monotonic() + 150
                    while not (peer/'warm.ready').exists():
                        if time.monotonic() > deadline or (peer/'cleanup.json').exists():
                            raise RuntimeError(f'Peer failed to warm up: {peer}')
                        time.sleep(0.01)
                result['batch_start_ns'] = clock()
                print('C64',result['four_matches'],flush=True)
                result['stagger_ms']=getattr(a,'stagger_ms',0)
                rows=asyncio.run(batch(url,prompts,1024,64,stagger_ms=result['stagger_ms']))
                write(path/'stream.json',rows)
                result.update(summarize(rows))
                result['reference_matches']=sum(r['text']==reference[p] for p,r in zip(prompts,rows))
    finally:
        try:
            sampler.stop(path/'memory.jsonl')
        finally:
            if proc is not None and proc.poll() is None:
                kv.stop_server(proc,kv.GPUS)
        if proc is not None:
            result['read_bytes']=512*(resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock-blocks)
        jit_state('after')
        after=identity()
        write(path/'after.json',after)
        remaining=sorted(set(kv.gpu_processes(kv.GPUS))-set(getattr(a,'daemon_pids',[])))
        write(path/'cleanup.json',dict(remaining=remaining))
        if arch and a.save:
            result['bytes']=sum(p.stat().st_size for p in arch.rglob('*') if p.is_file())
            before['archive']=after['archive']
        if 'ready' in result:
            for k,left,right in [('startup',start,ready),('request',ready,clock())]:
                result[k+'_mib']=max((dev['used_bytes'] for row in sampler.rows if left<=row['perf_ns']<=right
                                      for dev in row['devices'].values()),default=0)/2**20
        result['identical']=before==after
        write(path/'summary.json',result)
        print('RESULT',result,flush=True)
        assert before==after and not remaining and not sampler.errors
    if a.arm=='F':
        last=read(path/'evidence/final.json')['execution']
        assert all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs']==22 for r in last['rank_final'])
        print('KV',last['memory_budget']['kv_group_limit'],last['kv_preemptions'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('arm')
    parser.add_argument('name')
    parser.add_argument('--archive')
    parser.add_argument('--tokens',type=int)
    parser.add_argument('--fraction',type=float)
    parser.add_argument('--disable-turnover', action='store_true')
    parser.add_argument('--peer', type=Path, help='New paired run directory for a synchronized C64 start')
    parser.add_argument('--gpus', type=int, nargs=4, default=kv.GPUS)
    for name in ['save','probe','cold','check']:
        parser.add_argument('--'+name,action='store_true')
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    signal.alarm(660)
    args=parser.parse_args()
    if args.gpus not in ([0,1,2,3], [4,5,6,7]) or (args.arm == 'P' and args.gpus != kv.GPUS):
        parser.error('Select a supported TP4 group (IPC daemon requires 4-7)')
    if args.disable_turnover and args.arm != 'F':
        parser.error('--disable-turnover requires Ember')
    kv.GPUS = args.gpus
    if args.arm=='P':
        with tempfile.TemporaryDirectory(prefix='p02-',dir='/tmp') as args.ipc:
            preload(args)
    else:
        run(args)
