"""Worker-local CUDA event timelines for the cold C64 mixed graph ablation."""
from pathlib import Path
import json
import os
from time import perf_counter_ns as clock


def sample_decode(dst, graphs, compute, rows):
    """Rank zero, every 16th matching step. Read events only after the close fence."""
    import torch
    execute, close = graphs.execute, graphs.close
    events = []
    matches = 0
    histogram = {}

    def timed(plan, **kwargs):
        nonlocal matches
        n = len(plan.tasks)
        histogram[n] = histogram.get(n,0)+1
        if n == rows:
            matches += 1
            if matches % 16 == 0:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(compute)
                result = execute(plan, **kwargs)
                end.record(compute)
                events.append((start, end))
                return result
        return execute(plan, **kwargs)

    def finish():
        dst.write_text(json.dumps(dict(rows=rows, matches=matches, histogram=histogram, bucket=graphs.bucket_rows[rows],
                                      ms=[a.elapsed_time(b) for a,b in events])))
        close()

    graphs.execute, graphs.close = timed, finish


def attach(target, rank, preparation, pipeline, compute):
    if rows := os.environ.get('EMBER_PROFILE_DECODE_ROWS'):
        if rank == 0:
            sample_decode(Path(target)/'decode.json', preparation.graphs, compute, int(rows))
        return
    """Installed once after LOAD. The normal timeline adds no new fences."""
    import torch
    from ember.execution import mixed_buckets
    p=preparation.prefill
    if os.environ.get('EMBER_TURNOVER_EVENTS')=='short':
        from experiments.tp_turnover import mixed_attention_probe
        return mixed_attention_probe(preparation)
    dst=Path(target)
    if os.environ.get('EMBER_MIXED_PAIR')=='fa3':
        from experiments.mixed_tuned import fa3_diagnosis
        return fa3_diagnosis(dst,rank,preparation)
    paired=os.environ.get('EMBER_MIXED_PAIR')=='1'
    lanes=[{k:torch.cuda.Event(enable_timing=True) for k in
            ('begin','dispatch','body','output','end','copy','alternative','done')} for _ in range(3)]
    for lane in lanes:
        for e in lane.values():
            e.record(compute)
    compute.synchronize()
    data=[]
    active=previous=command=None
    count=pairs=0
    prepare,drain,submit=preparation.prepare,pipeline.drain,pipeline.submit
    prefill,decode=p.batch,preparation.graphs.execute
    replay,raw=p.graphs.replay,p.model.model.prefill_chunk
    if os.environ.get('EMBER_TURNOVER_EVENTS')=='device':
        from experiments.tp_turnover import operator_timer
        measure_ops,finish_ops=operator_timer(p.stream)
        original=raw
        raw=lambda *a,**kw:measure_ops(original,*a,**kw)
    else:
        finish_ops=None
    bind,upload=p.graphs.bind_mixed,mixed_buckets.upload_plan

    def capture_prepare(c,pipe):
        nonlocal command
        started=clock()
        command=dict(op=c['op'])
        result=prepare(c,pipe)
        command['prep_us']=(clock()-started)/1000
        if c['op']=='prefill_batch':
            att,packet,_=result[1]
            entry=getattr(att,'graph_entry',None)
            d=c.get('mixed_decode')
            command.update(kind='mixed' if d else 'prompt',rows=packet[0],requests=len(c['chunks']),
                           decode=len(d.tasks) if d else 0,samples=packet[1],backend=att.wrapper._backend,
                           cap=entry.shape[0] if entry else 0,exact=bool(entry and not entry.bucket),
                           context=sum(t.start for t in c['chunks']))
            if paired and entry and entry.bucket=='fa3':
                # Rebuild the unpadded FA3 descriptors in the unused original
                # preparation slot. FA2 already uses that eager plan directly.
                a=preparation.attentions[1-preparation.slot]
                cfg=p.model.config
                with torch.cuda.stream(preparation.stream):
                    a.plan_batch(c['chunks'],c['block_tables'],page_size=p.config.block_size,
                                 num_qo_heads=cfg.num_attention_heads,num_kv_heads=cfg.num_key_value_heads,
                                 head_dim=cfg.head_dim,dtype=p.cache.key.dtype)
                preparation.stream.synchronize()
        elif c['op']=='execute':
            command.update(kind='decode',rows=len(c['plan'].tasks))
        return result

    def capture_bind(*args):
        t=clock()
        out=bind(*args)
        command['bind_us']=(clock()-t)/1000
        return out

    def finish():
        # Read only events already covered by the original pipeline fence.
        nonlocal previous,active
        e,r=active
        def ms(x,y):
            return e[x].elapsed_time(e[y])
        r['gap']=previous.elapsed_time(e['begin']) if previous is not None else 0.
        previous=e['end']
        r.update(total=ms('begin','end'),dispatch=ms('begin','dispatch'))
        if r['kind']!='decode':
            r.update(front=ms('dispatch','body'),body=ms('body','output'),tail=ms('output','end'))
            if r.get('copied'):
                r['upload']=ms('body','copy')
            if 'mismatches' in r:
                r['alternative']=ms('alternative','done')
        if finish_ops:
            finish_ops(r)
        data.append(r)
        active=None

    def capture_drain():
        nonlocal active,count
        start=clock()
        drain()
        now=clock()
        if active:
            finish()
        if 'kind' in command:
            lane=lanes[count%3]
            count+=1
            active=(lane,command)
            command.update(wait_us=(now-start)/1000,begin_ns=clock())
            lane['begin'].record(compute)
        elif command['op']=='close':
            (dst/f'rank-{rank}.json').write_text(json.dumps(data,separators=(',',':')))

    def capture_submit(stream):
        e,r=active
        e['end'].record(stream)
        submit(stream)
        r['issue_us']=(clock()-r['begin_ns'])/1000

    def submit_prefill(*args,**kw):
        active[0]['dispatch'].record(compute)
        return prefill(*args,**kw)

    def submit_decode(*args,**kw):
        active[0]['dispatch'].record(compute)
        return decode(*args,**kw)

    def capture_upload(*args):
        upload(*args)
        active[0]['copy'].record(p.stream)
        active[1]['copied']=True

    def body(fn,*args,**kw):
        e,r=active
        e['body'].record(p.stream)
        start=clock()
        answer=fn(*args,**kw)
        r['body_issue_us']=(clock()-start)/1000
        e['output'].record(p.stream)
        return answer

    def measure_graph(att):
        nonlocal pairs
        if not paired or not att.graph_entry.bucket:
            return body(replay,att)
        # Isolated diagnostic only. Reapply the causal append at the same
        # private slots, as in the correctness audit. Keep the graph result.
        e,r=active
        n=r['rows']
        v=p.step_resources.device_views['prefill']
        ids,pos,slots=(v[k][:n] for k in ('tokens','positions','slots'))
        eager=preparation.attentions[1-preparation.slot]
        def original():
            e['alternative'].record(p.stream)
            x=raw(ids,slots,slots[:0],p.cache,eager,positions=pos)
            e['done'].record(p.stream)
            return x
        pairs+=1
        r['graph_first']=bool(pairs%2)
        p.stream.synchronize()
        if r['graph_first']:
            result=body(replay,att)[:n].clone()
            p.stream.synchronize()
            ref=original()
        else:
            ref=original().clone()
            p.stream.synchronize()
            result=body(replay,att)[:n]
        r['mismatches']=int(not torch.equal(ref,result))
        return result

    preparation.prepare=capture_prepare
    pipeline.drain=capture_drain
    pipeline.submit=capture_submit
    p.batch=submit_prefill
    preparation.graphs.execute=submit_decode
    p.graphs.replay=measure_graph
    p.model.model.prefill_chunk=lambda *a,**kw:body(raw,*a,**kw)
    p.graphs.bind_mixed=capture_bind
    mixed_buckets.upload_plan=capture_upload


def run(out,lease,stage):
    from benchmarks.core import read, write, digest
    from experiments import kv_fixed_ablation as kv
    from experiments.mixed_backbone_probe import distribution
    os.environ.update(kv.FLAGS)
    original=kv.RUNS/'mixed-buckets-c64-20261212-v5'
    old=original/('base' if stage=='base' else 'candidate')
    cfg=read(old/'config.json')
    kv.ARCHIVE=Path(cfg['archive'])
    assert out.parent==kv.RUNS and kv.ROOT==Path('/home/kanascale/Ember')
    source=read(original/(old.name+'-source.json'))
    assert digest(kv.ARCHIVE/'complete.json')==source['archive']
    profile=out/stage
    before=kv.identity(Path(cfg['model']))
    before_source=digest(Path(__file__))
    assert source['commit']==before['commit']
    write(out/(stage+'-identity.json'),before)
    (out/(stage+'.patch')).write_text(kv.git('diff','HEAD','--binary'))
    write(out/(stage+'-source.json'),dict(driver=before_source,archive=source['archive'],
                                    commit=source['commit'],status=before['status']))
    kv.FLAGS.update(EMBER_MIXED_PROFILE=str(profile),EMBER_MIXED_PAIR=str(int(stage=='pair')))
    results=kv.unit(profile,lease,193,cfg,before,load_budget_mib=cfg['load_device_memory_budget_mib'])
    assert before_source==digest(Path(__file__)) and cfg==read(profile/'config.json')
    info=distribution(profile)
    assert read(old/'outputs.json')==read(profile/'outputs.json') and not results['historical_mismatches']
    for i in range(4):
        trace=read(profile/f'rank-{i}.json')
        assert len(trace)==sum(info['graph_replay_buckets'].values())+info['prefill_batch_calls']
        assert sum(x['kind']=='mixed' for x in trace)==info['mixed_forward_batches']
        assert sum(bool(x.get('cap')) for x in trace)==info['prefill_graphs']['replays']
        assert all(0<x['total'] and x['gap']>=0 for x in trace)
        pair=[x for x in trace if 'alternative' in x]
        assert len(pair)==(sum(v[0] for v in info['prefill_graphs']['buckets'].values()) if stage=='pair' else 0)
        print(stage,i,len(trace),sum(x['total']+x['gap'] for x in trace)/1000,
              'paired',len(pair),'hidden step diffs',sum(x['mismatches'] for x in pair),flush=True)


if __name__=='__main__':
    import sys
    import signal
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
        signal.signal(sig,stop)
    root=Path(sys.argv[1]).absolute()
    root.mkdir(exist_ok=True)
    for name in sys.argv[3:]:
        assert name in ('base','candidate','pair')
        run(root,sys.argv[2],name)
