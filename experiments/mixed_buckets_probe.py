"""C64 mixed backbone ablation, keeping scheduling and physical KV capacity fixed."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import random
import signal
import sys
import time
from benchmarks.core import digest, read, write
from experiments import kv_fixed_ablation as kv
from experiments.mixed_backbone_check import launch
from experiments.mixed_backbone_probe import distribution


FIRST=kv.RUNS/'mixed-backbone-c64-20261212'
TARGETS=(47,62,77,122,167,212,242,302,377,437,497)
EXTRA=(137,152,182,407,257,347)
SHORT=((31,106),(30,111),(29,119),(29,157),(31,376),(30,481))


def controls(engine):
    rng=random.Random(1024)
    def ids(n):
        return [rng.randrange(100,40000) for _ in range(n)]
    def submit(prompts,n):
        return [f.result()['token_ids'] for f in engine.submit_token_ids(prompts,n)]
    prefixes=[ids(512) for _ in range(32)]
    tokens=submit([p+[9] for p in prefixes],1)
    # Feed the same prefix pages and decode futures through the model. A full
    # first step leaves d decode tokens and 32-d page-size chunks for step two.
    rpc=engine._rpc
    times=[]
    def fenced(op,**args):
        if times and 'ms' not in times[-1]:
            rpc('flush',kv_residency=None)
            t=times[-1]
            t['ms']=(time.perf_counter_ns()-t.pop('begin'))/1e6
        if args.get('mixed_decode') is not None:
            chunks=args['chunks']
            row=dict(rows=sum(len(c.token_ids) for c in chunks),batch=len(chunks),
                     decode=len(args['mixed_decode'].tasks),sample=sum(c.sample for c in chunks))
            rpc('flush',kv_residency=None)
            times.append(row)
            row['begin']=time.perf_counter_ns()
        return rpc(op,**args)
    engine._rpc=fenced
    try:
        for n in TARGETS:
            d=(512-n)//15
            lengths=[2048//d+int(i<2048%d) for i in range(d)]+[16]*(32-d)
            tokens.extend(submit([p+ids(length) for p,length in zip(prefixes,lengths)],4))
        # Identical token capacity, different counts of active requests.
        # The final case also tests zeroed input slots in the large bucket.
        for d,n in ((2,2048),(16,2048),(30,2037)):
            lengths=[2048//d+int(i<2048%d) for i in range(d)]+[n-d]
            tokens.extend(submit([p+ids(length) for p,length in zip(prefixes,lengths)],4))
        for n in EXTRA:
            d=(512-n)//15
            lengths=[2048//d+int(i<2048%d) for i in range(d)]+[16]*(32-d)
            tokens.extend(submit([p+ids(length) for p,length in zip(prefixes,lengths)],4))
        for b,n in SHORT:
            # Exercise shorter page arrays with ragged splits and 1-3 unused requests.
            d=max(1,(16*b-n)//15)
            lengths=[2048//d+int(i<2048%d) for i in range(d)]+[16]*(b-d)
            lengths[-1]+=n-d-16*(b-d)
            tokens.extend(submit([p+ids(length) for p,length in zip(prefixes,lengths)],4))
    finally:
        engine._rpc=rpc
    return tokens,times


def child(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg=ParallelConfig(**read(folder/'config.json'))
    start=time.perf_counter()
    engine=DistributedEngine(cfg)
    ready=time.perf_counter()-start
    try:
        engine.tokenizer.eos_token_id=None
        tokens,times=controls(engine)
    finally:
        engine.close()
    stats=engine.execution_stats()
    write(folder/'result.json',dict(tokens=tokens,ready_s=ready,steps=times,execution=stats))
    assert [t['rows'] for t in times]==[*TARGETS,2048,2048,2037,*EXTRA,*(n for _,n in SHORT)],times
    assert len(stats['rank_final'])==4 and stats['kv_preemptions']==0
    for rank in stats['rank_final']:
        assert rank['prefill_graphs']==stats['rank_final'][0]['prefill_graphs']
        if cfg.mode=='load':
            assert rank['capture_calls']==rank['cuda_capture_calls']==0


def run(out,stage,lease,reference):
    candidate=stage not in ('reference','base','savebase')
    archive=out/'archive' if candidate else FIRST/'archive-v2'
    kv.ARCHIVE=FIRST/'archive-v2' if stage=='save' else archive
    cfg=read(FIRST/'candidate/config.json')
    if candidate:
        cfg.update(mixed_backbone='buckets-v1',archive=str(archive))
    dest=out/stage
    if stage in ('reference','save','restore','savebase','audit'):
        state=kv.verify_lease(lease,kv.GPUS)
        end=next(a['end'] for a in state['my_allocations'] if a['id']==lease)
        assert (datetime.fromisoformat(end)-datetime.fromisoformat(state['now'])).total_seconds()>300
        assert not kv.gpu_processes(kv.GPUS)
        if stage=='savebase':
            cfg.update(mode='save',load_device_memory_budget_mib=0,archive=str(out/'archive-first'))
        if stage=='save':
            assert not archive.exists()
            cfg.update(mode='save',load_device_memory_budget_mib=0)
        flags=read(FIRST/'candidate/server.json')['env']
        if stage in ('save','audit'):
            flags['EMBER_MIXED_HIDDEN_AUDIT']='1'
        if stage in ('restore','audit'):
            cfg['load_device_memory_budget_mib']=23880
        r=launch(dest,cfg,state,lease,flags,__file__)
        g=r['execution']['rank_final'][0]['prefill_graphs']
        print(stage,'ready',round(r['ready_s'],3),'hits',g['mixed_replays'],g['buckets'],
              'ms',round(sum(t['ms'] for t in r['steps']),2),flush=True)
        if candidate:
            ref=read(out/'savebase/result.json' if stage=='save' and (out/'savebase/result.json').exists()
                     else reference/'result.json')
            assert [{k:v for k,v in t.items() if k!='ms'} for t in ref['steps']]==[
                {k:v for k,v in t.items() if k!='ms'} for t in r['steps']]
            mismatches=[(i,x,y) for i,(x,y) in enumerate(zip(ref['tokens'],r['tokens'])) if x!=y]
            if stage=='save':
                print('SAVE cross-process request differences',len(mismatches),flush=True)
            else:
                assert r['tokens']==ref['tokens'],(len(mismatches),mismatches[:5])
            if stage in ('save','audit'):
                diff=[x for x in g['hidden_audit'] if x[2]]
                print('HIDDEN',len(g['hidden_audit']),'diff',diff,flush=True)
                assert len(g['hidden_audit'])==g['mixed_replays'] and not diff
            assert all(v[0] for v in g['buckets'].values())
            if stage=='restore':
                saved=read(out/'save/result.json')
                print('SAVE/LOAD mismatched requests',sum(x!=y for x,y in zip(saved['tokens'],r['tokens'])))
        return
    # Size the LOAD binding only. Physical KV and the external 24 GiB limit
    # stay identical; unit checks the actual group count and full NVML trace.
    probe=read(out/'restore/result.json' if candidate else reference/'result.json')
    non_kv=max(probe['execution']['memory_budget']['rank_non_kv_bytes'])/kv.MIB
    budget=round(non_kv)+15+32*193
    assert budget<=24576
    before=kv.identity(Path(cfg['model']))
    driver=Path(__file__)
    write(out/f'{stage}-source.json',dict(status=before['status'],commit=before['commit'],
          driver=digest(driver),archive=digest(archive/'complete.json'),non_kv_mib=non_kv,budget=budget))
    write(out/f'{stage}-identity.json',before)
    (out/f'{stage}.patch').write_text(kv.git('diff','HEAD','--binary'))
    (out/f'{stage}-driver.txt').write_bytes(driver.read_bytes())
    result=kv.unit(dest,lease,193,cfg,before,load_budget_mib=budget)
    report=distribution(dest)
    assert result['historical_mismatches']==0 and driver.read_bytes()==(out/f'{stage}-driver.txt').read_bytes()
    if candidate:
        assert read(out/'base/outputs.json')==read(dest/'outputs.json')
        assert report['prefill_graphs']['mixed_replays']>0
        write(out/'comparison.json',{s:read(out/s/'result.json') for s in ('base','candidate')})


if __name__=='__main__':
    if sys.argv[1:2]==['--child']:
        child(Path(sys.argv[2]))
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--allocation-id',required=True)
        parser.add_argument('--output',required=True,type=Path)
        parser.add_argument('--reference-dir',type=Path)
        parser.add_argument('stages',nargs='+',choices=('reference','savebase','save','restore','audit','base','candidate'))
        args=parser.parse_args()
        out=args.output.absolute()
        assert kv.ROOT==Path('/home/kanascale/Ember') and out.parent==kv.RUNS
        out.mkdir(exist_ok=True)
        os.environ.update(kv.FLAGS)
        def stop(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
            signal.signal(sig,stop)
        for stage in args.stages:
            run(out,stage,args.allocation_id,args.reference_dir or out/'reference')
