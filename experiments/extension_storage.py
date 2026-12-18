"""Persist a repeated whole-page prompt, reopen it in a different LOAD process."""
from pathlib import Path
import json,sys,time
from experiments.extension_fair import Sink


def main(out,phase,start):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from ember.cache.external_prefix import FileStore
    root=out.parents[1]/'service-20261217/native-p19aextcheck-bench'
    c=ParallelConfig(**json.loads((root/'config.json').read_text()))
    e=DistributedEngine(c,log_dir=out/(phase+'-ranks'))
    try:
        ready=time.monotonic()-start
        (out/(phase+'.ready')).touch()
        e.tokenizer.eos_token_id=None
        ids=e.tokenizer.encode('Describe this series of historical events. '+('Paris Berlin Rome Madrid '*250),add_special_tokens=True)[:513]
        assert len(ids)==513
        store=FileStore(out/'prefixes',capacity_bytes=160*1024**2)
        def attach(version):
            e.enable_host_cache(16,store=store,version=version,staging_mib=256)
        def ask():
            sink=Sink()
            t=time.monotonic()
            answer=e.submit_token_ids([ids],32,stream_sinks=[sink])[0].result(60)
            return dict(first=sink.times[0]-t,elapsed=time.monotonic()-t,ids=answer['token_ids'])
        def fetch():
            t=time.monotonic()
            count=e.prefetch_kv(ids).result(60)
            return count,time.monotonic()-t
        e.generate('Warm up dispatch',4)
        attach('r1')
        result=dict(ready=ready,phase=phase)
        if phase=='write':
            baseline=ask()
            repeated=ask()
            e.kv_memory()
            e.enable_host_cache(0)
            files=list((out/'prefixes').glob('*.kv'))
            assert len(files)==1 and baseline['ids']==repeated['ids']
            result.update(baseline=baseline,repeat=repeated,bytes=files[0].stat().st_size)
        else:
            ref=json.loads((out/'write.json').read_text())['baseline']['ids']
            attach('other')
            assert fetch()[0]==0
            attach('r1')
            n,seconds=fetch()
            assert n==512,n
            assert e.prefetch_kv(ids).result(30)==0
            restored=ask()
            stats=e.execution_stats()['host_cache']
            assert restored['ids']==ref
            e.trim_kv_cache()
            baseline=ask()
            assert baseline['ids']==ref
            result.update(tokens=n,prefetch=seconds,restored=restored,recompute=baseline,
                          stats=stats,including_prefetch=seconds+restored['first'])
            # A cold estimate is calibrated by the forced restore above.
            recompute_ms=max(0,baseline['first']-restored['first'])*1000
            def run(gate):
                e.trim_kv_cache()
                sinks=[Sink() for _ in range(4)]
                t=time.monotonic()
                selected=e.prefetch_kv(ids,recompute_ms=recompute_ms).result(30) if gate else 0
                jobs=e.submit_token_ids([ids]*4,32,stream_sinks=sinks)
                answers=[j.result(60)['token_ids'] for j in jobs]
                assert answers==[ref]*4
                elapsed=time.monotonic()-t
                ticks=sorted(t for s in sinks for t in s.times)
                assert max(s.times[0] for s in sinks)<ticks[31]<ticks[95]<min(s.times[-1] for s in sinks)
                return dict(first=ticks[0]-t,total=elapsed,steady=ticks[95]-ticks[31],selected=selected)
            def window(gate):
                run(gate)
                data=[run(gate) for _ in range(3)]
                return dict(first=sum(r['first'] for r in data)/3,selected=[r['selected'] for r in data],
                            steady=192/sum(r['steady'] for r in data),overall=384/sum(r['total'] for r in data))
            result.update(direct=window(False),policy=window(True),recompute_ms=recompute_ms)
            e.trim_kv_cache()
            t=time.monotonic()
            future=e.prefetch_kv(ids,recompute_ms=recompute_ms,lead_ms=500)
            work=e.generate('The capital of France is',32)
            lead=time.monotonic()-t
            assert future.result(30)==512 and work['token_ids'][0]==12095
            visible=time.monotonic()-t-lead
            hit=ask()
            assert hit['ids']==ref
            result.update(lead=lead,exposed=visible,after_work=hit['first'],decision=e.execution_stats()['host_cache'])
            e.trim_kv_cache()
            attach('r1')
            miss=e.prefetch_kv([123]+ids[1:]).result(30)
            assert miss==0
        print(result,flush=True)
    finally:
        e.close()
    stats=e.execution_stats()
    assert not stats['kv_preemptions'] and not any(r['cuda_capture_calls'] for r in stats['rank_final'])
    (out/(phase+'.json')).write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
