"""Verify SM90 prefill on live C64 operands and compare graph scheduling on one archive."""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time

from benchmarks.core import read, write, digest
from experiments import kv_fixed_ablation as kv
from experiments.mixed_backbone_check import launch
from experiments.mixed_backbone_probe import distribution

OLD=kv.RUNS/'mixed-tuned-c64-20261212'
SOURCE=kv.RUNS/'mixed-profile-c64-20261212-v2'/'pair'/'client/measure/profile_export_raw.jsonl'


def attach_comparison(folder,rank,prep):
    import torch
    capture=prep.prepare
    data=[]
    pending=None
    def prepare(command,pipe):
        nonlocal pending
        result=capture(command,pipe)
        if command['op']=='close':
            write(Path(folder)/f'attention-{rank}.json',data)
        if command['op']!='prefill_batch':
            return result
        a,packet,_=result[1]
        if a.wrapper._backend=='fa3' and command.get('mixed_decode') is not None:
            chunks=command['chunks']
            pending=dict(batch=len(chunks),decode=len(command['mixed_decode'].tasks),rows=packet[0],
                         chunks=[(c.start,len(c.token_ids)) for c in chunks],layers=[])
            data.append(pending)
        else:
            pending=None
        return result
    def checked(run):
        def measure(q,cache,*,out=None):
            if pending is None:
                return run(q,cache,out=out)
            # Same stream, inputs, output address, live planner, no graph replay.
            actual=run(q,cache,out=out).clone()
            repeat=run(q,cache,out=out)
            pending['layers'].append(int(torch.count_nonzero(actual!=repeat)))
            return actual
        return measure
    prep.prepare=prepare
    for att in prep.attentions:
        att.run=checked(att.run)


def child(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg=ParallelConfig(**read(folder/'config.json'))
    started=time.perf_counter()
    engine=DistributedEngine(cfg)
    ready=time.perf_counter()-started
    try:
        engine.tokenizer.eos_token_id=None
        records=sorted((json.loads(line) for line in SOURCE.open()),key=lambda r:r['start_perf_ns'])
        tokens=[f.result()['token_ids'] for f in engine.submit_many(
                  [r['payload']['prompt'] for r in records[:32]],36)]
        # One unavoidable tail. 31 decoders and one long prompt produce
        # 41 live rows on the default path and 48 with the archived target.
        prompts=[[700+i]*48 for i in range(31)]+[[800]*2587]
        tail=[f.result()['token_ids'] for f in engine.submit_token_ids(prompts,8)]
    finally:
        engine.close()
    stats=engine.execution_stats()
    write(folder/'result.json',dict(tokens=tokens,tail=tail,ready=ready,execution=stats))
    assert len(tokens)==32 and all(len(x)==36 for x in tokens)
    assert len(tail)==32 and all(len(x)==8 for x in tail)
    assert not stats['kv_preemptions']
    for rank in stats['rank_startup']:
        if cfg.fa3_fence:
            assert rank['stages']['fa3_fence']==str(Path(cfg.fa3_fence).resolve())
        if cfg.mode=='load':
            assert rank['capture_calls']==rank['cuda_capture_calls']==0


def run(out,lease,stage):
    dest=out/('save-v2' if stage=='save' else stage)
    cfg=read(OLD/'candidate/config.json')
    fixed=stage not in ('original','stock')
    archive=out/'archive-v2'
    kv.ARCHIVE=Path(cfg['archive']) if not fixed or stage=='save' else archive
    lib=read(out/'kernel-v2/identity.json')
    binary=Path(lib['library'] if fixed else lib['stock'])
    expected=lib['patched' if fixed else 'original']
    assert digest(binary)==expected
    if fixed:
        cfg.update(fa3_fence=lib['library'],archive=str(archive))
    if stage in ('check','check-cohort','align','pack','cohort'):
        cfg['graph_schedule']={'check':'align','check-cohort':'cohort'}.get(stage,stage)
    if stage in ('check-eager','cohort-eager'):
        cfg['graph_schedule']='cohort'
        kv.FLAGS['EMBER_ABLATE_PREFILL_2048_16']='1'
    else:
        kv.FLAGS.pop('EMBER_ABLATE_PREFILL_2048_16',None)
    if stage in ('original','save','restore','check','check-cohort','check-eager'):
        state=kv.verify_lease(lease,kv.GPUS)
        end=next(a['end'] for a in state['my_allocations'] if a['id']==lease)
        assert (datetime.fromisoformat(end)-datetime.fromisoformat(state['now'])).total_seconds()>300
        assert not kv.gpu_processes(kv.GPUS)
        if stage=='save':
            assert not archive.exists()
            cfg.update(mode='save',load_device_memory_budget_mib=0)
        env=read(OLD/'candidate/server.json')['env']
        env.update(kv.FLAGS)
        if stage.startswith('check'):
            r=launch(dest,cfg,state,lease,env,__file__)
            ref=read(out/'restore/result.json')
            stats=r['execution']
            g=stats['rank_final'][0]['prefill_graphs']
            print('SCHEDULE',stats['graph_schedule'],g['by_shape'],flush=True)
            assert stats['memory_budget']['kv_group_limit']==193
            if stage=='check':
                assert stats['graph_schedule']['aligned_tails'] and g['buckets']['48:fa2'][0]
            elif stage=='check-eager':
                previous=read(out/'check-cohort/result.json')['execution']
                assert stats['graph_schedule']==previous['graph_schedule']
                assert all(not x['prefill_graphs']['by_shape']['2048x16'] for x in stats['rank_final'])
            else:
                assert g['by_shape']['2048x16'] and all(x['prefill_graphs']==g for x in stats['rank_final'])
            assert r['tokens']==ref['tokens'] and r['tail']==ref['tail']
            return
        env['EMBER_FA3_REPEAT']=str(dest)
        r=launch(dest,cfg,state,lease,env,__file__)
        assert digest(binary)==expected
        ranks=[read(dest/f'attention-{i}.json') for i in range(4)]
        assert all(all(len(t['layers'])==64 for t in rows) for rows in ranks)
        diff=[[(t['batch'],i,v) for t in rows for i,v in enumerate(t['layers']) if v] for rows in ranks]
        print(stage,r['ready'],[len(x) for x in ranks],list(map(len,diff)),
              [sum(y[2] for y in x) for x in diff],r['execution']['memory_budget'],flush=True)
        if stage!='original':
            ref=read(out/'original/result.json')
            print('tokens differing',sum(u!=v for a,b in zip(ref['tokens'],r['tokens']) for u,v in zip(a,b)),flush=True)
        if stage=='restore':
            assert [x['chunks'] for x in ranks[0]]==[x['chunks'] for x in read(out/'original/attention-0.json')]
            assert r['tokens']==ref['tokens'] and len(ranks[0])>=30 and not any(diff)
        return
    assert stage in ('stock','base','pack','align','cohort','cohort-eager')
    probe=read(out/('restore' if fixed else 'original')/'result.json')
    nonkv=max(probe['execution']['memory_budget']['rank_non_kv_bytes'])/kv.MIB
    budget=round(nonkv)+15+32*193
    assert budget<=24576
    before=kv.identity(Path(cfg['model']))
    driver=Path(__file__)
    write(out/f'{stage}-identity.json',before)
    write(out/f'{stage}-source.json',dict(status=before['status'],commit=before['commit'],
          driver=digest(driver),fa3=lib['patched' if fixed else 'original'],
          archive=digest(kv.ARCHIVE/'complete.json'),non_kv_mib=nonkv,budget=budget))
    (out/f'{stage}.patch').write_text(kv.git('diff','HEAD','--binary'))
    (out/f'{stage}-driver.txt').write_bytes(driver.read_bytes())
    result=kv.unit(dest,lease,193,cfg,before,load_budget_mib=budget)
    distribution(dest)
    final=read(dest/'evidence/final.json')['execution']
    write(dest/'schedule.json',final['graph_schedule'])
    print('SCHEDULE',stage,final['graph_schedule'],flush=True)
    assert not result['historical_mismatches'] and not result['preemptions']
    assert driver.read_bytes()==(out/f'{stage}-driver.txt').read_bytes()
    assert digest(binary)==expected
    assert read(OLD/'candidate/outputs.json')==read(dest/'outputs.json')
    if stage=='align':
        write(out/'comparison.json',{s:read(out/s/'result.json') for s in ('stock','base','pack','align')})
    if stage=='cohort-eager':
        assert not final['rank_final'][0]['prefill_graphs']['by_shape']['2048x16']
        write(out/'cohort-comparison.json',{s:read(out/s/'result.json') for s in ('cohort','cohort-eager')})


if __name__=='__main__':
    if sys.argv[1:2]==['--child']:
        child(Path(sys.argv[2]))
    else:
        def stop(*_):raise KeyboardInterrupt
        for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
            signal.signal(sig,stop)
        out=Path(sys.argv[1]).absolute()
        assert kv.ROOT==Path('/home/kanascale/Ember') and out.parent==kv.RUNS
        out.mkdir(exist_ok=True)
        os.environ.update(kv.FLAGS)
        for stage in sys.argv[3:]:
            run(out,sys.argv[2],stage)
