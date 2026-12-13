"""A/B/C startup ablation on h20, with stages.patch applied to the canonical checkout.
Run from Ember root with PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4,5,6,7.
A = ordinary warmup + early join; B = InitPlan + early join; C = InitPlan + late join.
The SAVE child is only used to create the non-InitPlan archive required by A.
Use the single arm "load" for the current production path without stages.patch.
"save-aot" exports CuTe and FlashInfer objects. Compare "plain", "aot", "full" and "early".
Add --steady to a LOAD to follow the five short requests with the sustained C64 fixture.
"""
import argparse
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import URLError

from benchmarks.core import read, write, digest
from benchmarks.memory import MemorySampler
from experiments import kv_fixed_ablation as kv, runtime_four_startup_metrics as http
from ember.distributed.config import ParallelConfig, model_identity, validate_archive

MODEL = 'Qwen3-32B'
FIRST = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
FOUR = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4 for i in range(4)]
clock = time.perf_counter


def resident(cfg):
    shards = sorted(Path(cfg['model']).glob('*.safetensors'))
    rows = subprocess.check_output(['fincore','-b','-n','-r','-o','RES,SIZE',*shards],text=True)
    values = [tuple(map(int,row.split())) for row in rows.splitlines()]
    assert len(values)==17
    page=os.sysconf('SC_PAGE_SIZE')
    return dict(files=len(values), resident=sum(a for a,b in values), size=sum(b for a,b in values),
                all_resident=all(a==(b+page-1)//page*page for a,b in values))


HERE = Path(__file__).resolve().parent
SAVE_TOOL = kv.ROOT/'experiments/runtime_startup_pipeline_gpu.py'


def identity(cfg, library=None):
    data = kv.identity(Path(cfg['model']))
    if library:
        for p in (library, kv.ROOT/'runtime/weight_transfer/transfer.cpp'):
            data['sha256'][str(p)] = digest(p)
    for p in [HERE/'run.py', HERE/'steady.py', HERE/'stages.patch', SAVE_TOOL, Path(http.__file__),
              kv.BASE/'load/summary.json']:
        data['sha256'][str(p)]=digest(p)
    data['diff_digest'] = hashlib.sha256(kv.git('diff','--binary','HEAD').encode()).hexdigest()
    return data


def inventory(archive):
    return {str(p.relative_to(archive)):digest(p) for p in sorted(archive.rglob('*')) if p.is_file()}


def first_request(url):
    body=dict(model=MODEL,prompt=FIRST,temperature=0,ignore_eos=True,max_tokens=32,
              stream=True,stream_options={'include_usage':True})
    req=Request(url+'/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    events=[]
    sent=clock()
    with urlopen(req,timeout=90) as stream:
        for line in stream:
            t=clock()
            if not line.startswith(b'data:'):continue
            value=line[5:].strip()
            if value==b'[DONE]':
                done=t
                break
            events.append((t,json.loads(value)))
        else:raise RuntimeError('SSE ended without DONE')
    pieces=[(t,c['text']) for t,v in events for c in v['choices'] if c.get('text')]
    assert any(v.get('usage',{}).get('completion_tokens')==32 for _,v in events)
    assert any(c.get('finish_reason')=='length' for _,v in events for c in v['choices'])
    return dict(sent=sent,first_content=pieces[0][0],done=done,pieces=pieces,
                text=''.join(s for _,s in pieces))


def run(path, lease, cfg, arm, stamp, port, *, library=None, native=False, steady=False, early_meta=False):
    saving = cfg['mode']=='save'
    archive = Path(cfg['archive'])
    use_plan = arm != 'A'
    flags=dict(kv.FLAGS,EMBER_LOAD_INIT_ARM=arm,EMBER_MODEL_STAGE_PROFILE='1',
               EMBER_NONFUSED_INIT_PLAN=str(int(use_plan)),EMBER_PREFILL_INIT_PLAN=str(int(use_plan)),
               CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1',PYTHONPATH=f'{kv.ROOT}:{kv.RUNTIME}',
               LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    if arm in ('load','save-aot','plain','aot','full','early'):
        flags.pop('EMBER_LOAD_INIT_ARM')
        flags['EMBER_PREFILL_AOT']=str(int(arm in ('save-aot','aot','full','early')))
        flags['EMBER_FLASHINFER_AOT']=str(int(arm in ('save-aot','full','early')))
        flags['EMBER_WEIGHT_ON_STORAGE']=str(int(arm=='early'))
    if native:
        assert library and arm == 'early'
        flags['EMBER_WEIGHT_TRANSFER_LIBRARY'] = str(library)
    if early_meta:
        assert native and cfg['pack_tp_buffers']
        flags['EMBER_EARLY_MODEL_META'] = '1'
    os.environ.update({k:v for k,v in flags.items() if k.startswith('EMBER_')})
    tp = ParallelConfig(**cfg)
    assert tp.uses_init_plan == use_plan
    if not saving:
        validate_archive(archive,dict(configuration=tp.compatibility(),model=model_identity(cfg['model'])))
    else:
        assert not archive.exists() and (arm=='save-aot' or not use_plan)
    contents=inventory(archive)
    state=kv.verify_lease(lease,kv.GPUS)
    claim=next(a for a in state['my_allocations'] if a['id']==lease)
    timeout = 420 if steady else 170
    assert (datetime.fromisoformat(claim['end'])-datetime.fromisoformat(state['now'])).total_seconds()>timeout+10
    assert not kv.gpu_processes(kv.GPUS)
    assert stamp==identity(cfg, library)
    path.mkdir()
    write(path/'allocation.json',state)
    write(path/'start-identity.json',stamp)
    (path/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    write(path/'config.json',cfg)
    write(path/'archive-before.json',contents)
    env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
         and k not in ('LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH')}
    env.update(flags)
    url=f'http://127.0.0.1:{port}'
    cmd=[kv.PYTHON,'-B','-m','benchmarks.ember_server','--config',str(path/'config.json'),
         '--model-name',MODEL,'--port',str(port),'--ignore-eos','--allocation-id',lease,
         '--evidence-dir',str(path/'evidence'),'--gpus','4','5','6','7']
    if saving:
        cmd=[kv.PYTHON,'-B',str(SAVE_TOOL),'--child',str(path/'config.json'),str(path)]
    if steady:
        assert not saving
        cmd.append('--record-tokens')
    write(path/'command.json',dict(argv=cmd,env=flags))
    cache=resident(cfg)
    write(path/'cache.json',cache)
    if not saving:
        assert cache['all_resident'], cache
    print('LAUNCH',path.name,cache,flush=True)
    ref=read(kv.BASE/'load/summary.json')
    proc=None
    sampler=MemorySampler(kv.GPUS)
    sampler.start()
    signal.alarm(timeout)
    try:
        with (path/'server.log').open('w') as log:
            begin=clock()
            proc=subprocess.Popen(cmd,cwd=kv.ROOT,env=env,start_new_session=True,stdout=log,stderr=log)
            if saving:
                assert proc.wait(timeout=110)==0, (path/'server.log').read_text()[-2500:]
                summary=read(path/'summary.json')
                assert summary['passed'] and all(r['capture_calls']==29 for r in summary['rank_startup'])
                seconds=read(path/'ready.json')['ready_monotonic']-begin
                write(path/'save-time.json',dict(engine_ready=seconds,including_validation=clock()-begin))
                print('SAVE validated',seconds,flush=True)
                return
            while proc.poll() is None and clock()-begin<95:
                try:
                    with urlopen(url+'/health',timeout=2) as r:
                        if r.status==200:
                            ready=clock()
                            break
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(.005)
            else:
                raise RuntimeError((path/'server.log').read_text()[-2200:])
            first=first_request(url)
            assert first['text']==ref['first']['text']
            four=http.four_requests(url,MODEL,FOUR)
            times=dict(popen=begin,ready=ready,first=first,four=four)
            write(path/'http.json',times)
            assert [r['text'] for r in four['requests']]==[r['text'] for r in ref['four']['requests']]
            print('PASS',path.name,'Ready',ready-begin,'first content',first['first_content']-begin,
                  '32 done',first['done']-begin,flush=True)
            if steady:
                from experiments.load_init_ablation.steady import measure
                measure(path, url, lease, stamp['commit'], cmd, flags)
    finally:
        signal.alarm(0)
        try:
            sampler.stop(path/'memory.jsonl')
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=35)
                except subprocess.TimeoutExpired:kv.stop_server(proc,kv.GPUS)
            pids=kv.gpu_processes(kv.GPUS)
            write(path/'cleanup.json',dict(remaining=pids))
            after=identity(cfg, library)
            write(path/'end-identity.json',after)
            now=inventory(archive)
            write(path/'archive-after.json',now)
            assert stamp==after and not pids
            if not saving:assert now==contents
    assert not sampler.errors
    info=read(path/'evidence/startup.json')
    e=info['execution']
    final=read(path/'evidence/final.json')['execution']
    assert len(e['rank_startup'])==len(final['rank_final'])==4
    for r,last in zip(e['rank_startup'],final['rank_final']):
        assert not (r['capture_calls'] or r['cuda_capture_calls'] or last['cuda_capture_calls'])
        g = r['graph_materialize']
        s = r['stages']
        assert ('early_model_meta' in s) == early_meta
        assert s['prefill_warmup_forward_calls']==(0 if use_plan else 2)
        assert g['warmup_forward_calls']==(0 if use_plan else 7)
        assert last['prefill_graphs']['graphs']==22
        w = s['weight_pipeline']
        assert w['chunks']==717 and w['bytes']==16382076928
        assert w.get('native_descriptors') == (707 if native else None)
        if arm in ('load','plain','aot','full','early'):
            assert 'load_arm' not in s and len(g['bucket_restored_seconds'])==7
            assert ('prefill_aot' in s)==('triton_key' in s)==(arm in ('aot','full','early'))
            assert ('flashinfer_aot' in s)==(arm in ('full','early'))
            assert s.get('weight_on_storage',False)==(arm=='early')
            continue
        assert s['load_arm']==arm
        assert (g['restored_decode'],g['restored_prefill'])==(7,22)
        assert w['first_copy_submitted']<=s['worker_start_monotonic']+s['pregraph_barrier_ready']
        if arm in ('A','B'):
            assert w['last_dma_observed']<=s['worker_start_monotonic']+s['after_pregraph_wait']
    assert not final['kv_preemptions']
    if steady:
        from experiments.load_init_ablation.steady import summarize
        summary = summarize(path)
        write(path/'steady.json', summary)
        print('STEADY', summary['steady_tps'], 'batch', summary['batch_tps'], flush=True)
    print('VERIFIED',arm,'groups',e['memory_budget']['kv_group_limit'],flush=True)
    return times


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('claim')
    p.add_argument('arms',nargs='*',default=['save','B','C','A'])
    p.add_argument('--archive-a',type=Path)
    p.add_argument('--archive-aot',type=Path)
    p.add_argument('--pack-tp-buffers',action='store_true')
    p.add_argument('--transfer-library',type=Path,help='Record the offline build in both arms')
    p.add_argument('--native-transfer',action='store_true')
    p.add_argument('--early-model-meta',action='store_true')
    p.add_argument('--steady',action='store_true')
    args=p.parse_args()
    folder=args.output.absolute()
    assert folder.parent==kv.RUNS and kv.ROOT==Path('/home/kanascale/Ember')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    cfg=read(kv.BASE/'load-config.json')
    if args.pack_tp_buffers:
        cfg['pack_tp_buffers']=True
    assert digest(kv.ARCHIVE/'complete.json')=='9287c69cce407364ef6edb0b0f46768af291ce0b7d8708fa9ad03f18b8d51c51'
    def stop(*_):raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGALRM):signal.signal(sig,stop)
    library=args.transfer_library.resolve() if args.transfer_library else None
    stamp=identity(cfg, library)
    folder.mkdir(exist_ok=True)
    if not (folder/'fixture.json').exists():
        write(folder/'fixture.json',dict(first=FIRST,four=FOUR))
    for arm in args.arms:
        assert arm in ('A','B','C','save','load','save-aot','plain','aot','full','early')
        path=folder/arm
        local=dict(cfg,archive=str(kv.ARCHIVE))
        if arm in ('A','save'):
            local['archive']=str((args.archive_a or folder/'archive-a').absolute())
        if arm in ('save-aot','plain','aot','full','early'):
            local['archive']=str((args.archive_aot or folder/'archive-aot').absolute())
        if arm in ('save','save-aot'):
            local.pop('load_device_memory_budget_mib')
            local['mode']='save'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        run(path,args.claim,local,'A' if arm=='save' else arm,stamp,port,
            library=library,native=args.native_transfer,steady=args.steady and local['mode']=='load',
            early_meta=args.early_model_meta)


if __name__=='__main__':main()
