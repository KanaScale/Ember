"""Profile-guided mixed graph SAVE / LOAD, same fixed-capacity cold fixture."""
import json
import os
from pathlib import Path
import signal
import sys
from datetime import datetime

from benchmarks.core import read, write, digest
from experiments import kv_fixed_ablation as kv, mixed_buckets_probe as probe
from experiments.mixed_backbone_check import launch
from experiments.mixed_backbone_probe import distribution

ORIG=kv.RUNS/'mixed-buckets-c64-20261212-v5'
TRACE=kv.RUNS/'mixed-profile-c64-20261212-v2'/'pair'/'rank-0.json'


def isolate_attention(q,cache,live,info,original,out,layer):
    """Copy only the live pages, preserving the failing Q, K, V and request lengths."""
    import torch
    from ember.execution.prefill_attention import PagedChunkAttention, batch_page_metadata
    chunks=info['chunks']
    qo,kv,ids,last=batch_page_metadata(chunks,info['block_tables'],16)
    index=torch.tensor(ids,device='cuda',dtype=torch.int64)
    assert torch.equal(index,live.wrapper._paged_kv_indices_buf[:len(ids)])
    compact=tuple(t.index_select(0,index) for t in cache)
    query=q.clone()
    scratch=torch.empty_like(query)
    alt=PagedChunkAttention(workspace=live.workspace)
    alt.plan_batch(chunks,[tuple(range(a,b)) for a,b in zip(kv,kv[1:])],
                   page_size=16,num_qo_heads=16,num_kv_heads=2,head_dim=128,dtype=q.dtype)
    assert alt.wrapper._backend=='fa3'
    def repeat(call):
        baseline=call().clone()
        diffs=[]
        for _ in range(15):
            x=call()
            diffs.append((x!=baseline).sum())
        return torch.stack(diffs).tolist()
    return dict(layer=layer,q_finite=bool(query.isfinite().all()),
                kv_finite=[bool(x.isfinite().all()) for x in compact],
                live=repeat(lambda:original(q,cache,out=out)),
                compact=repeat(lambda:alt.run(query,compact,out=scratch)),
                same_query=torch.equal(query,q),
                same_kv=all(torch.equal(x,t.index_select(0,index)) for x,t in zip(compact,cache)))


def fa3_diagnosis(dest,rank,prep):
    """Compare replay, graph planner, and both unpadded and padded eager plans."""
    import torch
    p=prep.prefill
    prepare=prep.prepare
    replay=p.graphs.replay
    report=[]
    info=None

    def before(c,pipe):
        nonlocal info
        result=prepare(c,pipe)
        info=None
        if c['op']=='close':
            write(Path(dest)/f'fa3-{rank}.json',report)
        if c.get('mixed_decode') is not None and len(c['chunks']) in (10,17,23):
            att,packet,_=result[1]
            if packet[0]==2048 and att.request_capacity:
                info=c
        return result

    def check(att):
        if info is None:
            return replay(att)
        chunks=info['chunks']
        live=prep.attentions[1-prep.slot]
        h=replay(att).clone()
        views=p.step_resources.device_views['prefill']
        ids,pos,slots=(views[k][:2048] for k in ('tokens','positions','slots'))
        def forward(a):
            return p.model.model.prefill_chunk(ids,slots,slots[:0],p.cache,a,positions=pos).clone()
        def compare(x,y):
            delta=x!=y
            rows=delta.any(dim=1).nonzero().flatten()
            return dict(elements=int(delta.sum()),rows=len(rows),first=rows[:8].tolist(),
                        max_abs=float((x.float()-y.float()).abs().max()))
        def plan(count):
            live.request_capacity=count
            cfg=p.model.config
            live.plan_batch(chunks,info['block_tables'],page_size=p.config.block_size,
                            num_qo_heads=cfg.num_attention_heads,num_kv_heads=cfg.num_key_value_heads,
                            head_dim=cfg.head_dim,dtype=p.cache.key.dtype)
            assert live.wrapper._backend=='fa3'
        same=forward(att)
        plan(0)
        original=live.run
        differences=[]
        repeated=[]
        isolated=[]
        def paired(q,cache,*,out=None):
            p.stream.synchronize()
            actual=original(q,cache,out=out).clone()
            duplicate=original(q,cache,out=out)
            repeated.append((actual!=duplicate).sum())
            if (Path(dest).name=='diagnose-operands' and not isolated and not torch.equal(actual,duplicate)):
                isolated.append(isolate_attention(q,cache,live,info,original,out,len(repeated)-1))
            other=att.run(q,cache)
            differences.append((actual!=other).sum())
            return actual
        live.run=paired
        raw=forward(live)
        live.run=original
        plan(32)
        padded=forward(live)
        live.request_capacity=0
        rows=[(c.start,len(c.token_ids)) for c in chunks]
        report.append(dict(batch=len(chunks),chunks=rows,slots_zero=int((slots==0).sum()),
                           replay_graph_plan=compare(h,same),replay_live=compare(h,raw),
                           replay_padded_live=compare(h,padded),live_padded_live=compare(raw,padded),
                           isolated=isolated,per_layer_live_repeat=torch.stack(repeated).tolist(),
                           per_layer_attention_differences=torch.stack(differences).tolist()))
        # Restore this command's original KV writes before continuing.
        return forward(att)

    prep.prepare=before
    p.graphs.replay=check


def child(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg=ParallelConfig(**read(folder/'config.json'))
    engine=DistributedEngine(cfg)
    try:
        engine.tokenizer.eos_token_id=None
        if folder.name.startswith('diagnose'):
            source=TRACE.parent/'client/measure/profile_export_raw.jsonl'
            records=sorted((json.loads(line) for line in source.open()),key=lambda r:r['start_perf_ns'])
            tokens=[f.result()['token_ids'] for f in engine.submit_many(
                      [r['payload']['prompt'] for r in records[:32]],36)]
            steps=[]
        else:
            probe.EXTRA=(*probe.EXTRA,467,197,272,392,452,482,107)
            tokens,steps=probe.controls(engine)
    finally:
        engine.close()
    stats=engine.execution_stats()
    write(folder/'result.json',dict(tokens=tokens,steps=steps,execution=stats))
    assert len(stats['rank_final'])==4 and stats['kv_preemptions']==0
    if cfg.mode=='load':
        for rank in stats['rank_final']:
            assert rank['capture_calls']==rank['cuda_capture_calls']==0


def run(out,lease,stage):
    candidate=not stage.startswith('diagnose') and stage not in ('reference','base')
    archive=out/'archive' if candidate else ORIG/'archive'
    kv.ARCHIVE=archive if stage!='save' else ORIG/'archive'
    cfg=read(ORIG/'candidate/config.json')
    dest=out/stage
    if candidate:
        cfg.update(mixed_backbone='buckets-v2',archive=str(archive))
    if stage.startswith('diagnose') or stage in ('reference','save','restore','restore-fixed'):
        state=kv.verify_lease(lease,kv.GPUS)
        end=next(a['end'] for a in state['my_allocations'] if a['id']==lease)
        assert (datetime.fromisoformat(end)-datetime.fromisoformat(state['now'])).total_seconds()>300
        assert not kv.gpu_processes(kv.GPUS)
        flags=read(ORIG/'candidate/server.json')['env']
        if stage.startswith('diagnose'):
            flags.update(EMBER_MIXED_PROFILE=str(dest),EMBER_MIXED_PAIR='fa3')
        if stage in ('restore','restore-fixed'):
            # 17670.875 MiB measured non-KV on the tuned H20 LOAD.
            cfg['load_device_memory_budget_mib']=17671+15+193*32
        if stage=='save':
            assert not archive.exists()
            cfg.update(mode='save',load_device_memory_budget_mib=0)
            flags['EMBER_MIXED_COST_TRACE']=str(TRACE)
        if candidate:
            flags['EMBER_MIXED_HIDDEN_AUDIT']='1'
        result=launch(dest,cfg,state,lease,flags,__file__)
        stats=result['execution']
        g=stats['rank_final'][0]['prefill_graphs']
        print(stage,stats['memory_budget'],g['mixed_replays'],g['buckets'],flush=True)
        if stage.startswith('diagnose'):
            for i in range(4):
                print(i,[(x['batch'],x['replay_graph_plan']['elements'],x['replay_live']['elements'],
                         x['replay_padded_live']['elements'],sum(x['per_layer_attention_differences']),
                         sum(x['per_layer_live_repeat']))
                          for x in read(dest/f'fa3-{i}.json')],flush=True)
        if candidate:
            assert all(r['prefill_graphs']==g for r in stats['rank_final'])
            assert len(g['hidden_audit'])==g['mixed_replays'] and all(not x[2] for x in g['hidden_audit'])
            if stage.startswith('restore'):
                first=read(out/'reference/result.json')
                assert stats['memory_budget']['kv_group_limit']==first['execution']['memory_budget']['kv_group_limit']==193
                assert result['tokens']==first['tokens']
                assert [(t['rows'],t['batch']) for t in result['steps']]==[(t['rows'],t['batch']) for t in first['steps']]
        return
    restored='restore-fixed' if (out/'restore-fixed').exists() else 'restore'
    probe_result=read(out/(restored if candidate else 'reference')/'result.json')
    nonkv=max(probe_result['execution']['memory_budget']['rank_non_kv_bytes'])/kv.MIB
    budget=round(nonkv)+15+32*193
    assert budget<=24576
    before=kv.identity(Path(cfg['model']))
    driver=Path(__file__)
    write(out/f'{stage}-identity.json',before)
    write(out/f'{stage}-source.json',dict(status=before['status'],commit=before['commit'],trace=digest(TRACE),
          driver=digest(driver),profiler=digest(Path(__file__).with_name('mixed_profile.py')),
          archive=digest(archive/'complete.json'),non_kv_mib=nonkv,budget=budget))
    (out/f'{stage}.patch').write_text(kv.git('diff','HEAD','--binary'))
    (out/f'{stage}-driver.txt').write_bytes(driver.read_bytes())
    if stage=='pair':
        kv.FLAGS.update(EMBER_MIXED_PROFILE=str(dest),EMBER_MIXED_PAIR='1')
    else:
        kv.FLAGS.pop('EMBER_MIXED_PROFILE',None)
        kv.FLAGS.pop('EMBER_MIXED_PAIR',None)
    result=kv.unit(dest,lease,193,cfg,before,load_budget_mib=budget)
    report=distribution(dest)
    assert not result['historical_mismatches'] and driver.read_bytes()==(out/f'{stage}-driver.txt').read_bytes()
    assert read(ORIG/'candidate/outputs.json')==read(dest/'outputs.json')
    if stage=='pair':
        for i in range(4):
            steps=[x for x in read(dest/f'rank-{i}.json') if 'alternative' in x]
            print('PAIRS',i,len(steps),sum(x['mismatches'] for x in steps),
                  sum(x['alternative']-x['body'] for x in steps),flush=True)
            assert steps and not any(x['mismatches'] for x in steps)
    elif stage=='candidate':
        assert read(out/'base/outputs.json')==read(dest/'outputs.json')
        write(out/'comparison.json',{s:read(out/s/'result.json') for s in ('base','candidate')})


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
            assert stage in ('diagnose','diagnose-repeat','diagnose-operands','reference','save','restore','restore-fixed',
                             'pair','base','candidate')
            run(out,sys.argv[2],stage)
