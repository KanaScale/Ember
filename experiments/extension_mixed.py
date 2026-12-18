"""TP4 LOAD, two speculative rows, ordinary decode and delayed prompt ingestion."""
from pathlib import Path
import sys
from threading import Event
from experiments.startup_fairness import clock,read,write


class Stream:
    def __init__(self,gate=False):
        self.gate=gate
        self.times=[]
        self.first=Event()
        self.go=Event()

    def put(self,ids):
        assert len(ids)==len(self.times)+1
        self.times.append(clock())
        if len(ids)==1 and self.gate:
            self.first.set()
            assert self.go.wait(20)


def bucket_probe(graphs,cache,tokens,block):
    """Compare the same visible prefix and write slot under different graph shapes."""
    import torch
    from ember.scheduling.scheduler import StepPlan,TokenTask
    cache.zero()
    counts={}
    for pos,token in enumerate(tokens):
        slot = block+pos
        task=TokenTask('probe',token,pos,slot,(),pos+1,True,tuple(range(1,slot//block+1)))
        for width,lane in [(4,0),(2,0),(8,0),(8,6),(16,8)]:
            entry=graphs.entries[width]
            pad=TokenTask('pad',0,0,0,(),1,True,(0,))
            plan=StepPlan((pad,)*lane+(task,))
            graphs._fill(entry,plan)
            top=int(graphs.replay(entry,plan)[lane])
            kv=torch.stack([cache.key[:,slot],cache.value[:,slot]])
            if width==4:
                ref=kv
                target=top
            else:
                diff=(kv!=ref).sum((0,2,3))
                counts.setdefault(f'{width}/{lane}',[]).append([int(diff.sum()),int((diff>0).sum()),target,top])
        cache.key[:,slot].copy_(ref[0])
        cache.value[:,slot].copy_(ref[1])
    cache.zero()
    torch.cuda.synchronize()
    return counts


def main(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg=ParallelConfig(**read(folder/'config.json'))
    engine=DistributedEngine(cfg)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id=None
        assert cfg.score_graph
        pattern='Repeat exactly: '+('red blue green '*10)+'red'
        prompts=['The capital of France is',pattern,pattern.replace('red','orange'),
                 'Summarize this text: '+('Apples grow on trees in the orchard. '*32)]
        def wave(prompts=prompts,stop=192,length=96):
            engine.trim_kv_cache()
            tail_steps,bonus=engine._tail_steps,engine._tail_bonus
            sinks=[Stream(i==0) for i in range(4)]
            gate=Stream(True)
            primed=engine.submit_generation('warm up',1,sink=gate)
            assert gate.first.wait(20)
            try:
                jobs=[engine.submit_generation(p,length,sink=sinks[i],
                      **(dict(speculative_tokens=3) if i else {})) for i,p in enumerate(prompts[:3])]
            finally:
                start=clock()
                gate.go.set()
            primed.result(20)
            try:
                assert sinks[0].first.wait(20)
                jobs.append(engine.submit_generation(prompts[3],length,sink=sinks[3]))
            finally:
                sinks[0].go.set()
            results=[f.result(90) for f in jobs]
            end=clock()
            ids=[r['token_ids'] for r in results]
            assert all(len(row)==length for row in ids)
            ticks=sorted(t for s in sinks for t in s.times)
            assert max(s.times[0] for s in sinks)<ticks[63]<ticks[stop-1]<min(s.times[-1] for s in sinks)
            return dict(ticks=[s.times for s in sinks],tail_steps=engine._tail_steps-tail_steps,
                        tail_bonus=engine._tail_bonus-bonus,ids=ids,stats=[r['speculation'] for r in results[1:3]],
                        start=start,end=end,left=ticks[63],right=ticks[stop-1],
                        ordinary_gap=max(b-a for a,b in zip(sinks[0].times,sinks[0].times[1:])),
                        first=sinks[0].times[0]-start)
        if 'traffic' in folder.name:
            from experiments.extension_traffic import measure
            return measure(engine,folder,wave)
        if 'bucketprobe' in folder.name:
            ref=read(folder.parent/'native-p19aextmixedtimeoff-service/service.json')['runs'][0]
            ids=engine.tokenizer.encode(prompts[0],add_special_tokens=True)+ref['ids'][0][:44]
            write(folder/'buckets.json',engine._diagnostic('teacher',tokens=ids,bucket_probe=True))
        warm=wave()
        runs=[wave() for _ in range(3)]
        write(folder/'waves.json',[warm,*runs])
        for r in runs:
            assert r['ids']==warm['ids'],[next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                                          for a,b in zip(r['ids'],warm['ids'])]
        rec=dict(verified=True,enabled=cfg.mixed_speculation,runs=runs,
                 steady=384e9/sum(r['right']-r['left'] for r in runs),
                 overall=1152e9/sum(r['end']-r['start'] for r in runs),
                 first=sum(r['first'] for r in runs)/3e6,
                 gap=max(r['ordinary_gap'] for r in runs)/1e6)
        print({k:v for k,v in rec.items() if k!='runs'},runs[0]['stats'],flush=True)
        if cfg.mixed_speculation:
            baseline=read(folder.parent/'native-p19aextmixedtimeoff-service/service.json')['runs'][0]
            rec['matches']=[sum(i==j for i,j in zip(x,y)) for x,y in zip(warm['ids'],baseline['ids'])]
            print(rec['matches'],flush=True)
            assert all(any(s.get('prefill_chunks') and s.get('ordinary_rows') for s in r['stats']) for r in runs)
            assert rec['matches']==[96]*4
        if cfg.mixed_speculation:
            def check(fail,*,control=False):
                from dataclasses import replace
                engine.config=replace(cfg,mixed_speculation=not control,mixed_lookahead=cfg.mixed_lookahead and not control)
                engine.trim_kv_cache()
                faults=[]
                rpc=engine._rpc
                def inject(op,**kw):
                    replies=rpc(op,**kw)
                    if kw.get('ordinary') and kw.get('verify_logits') and fail and not control and not faults:
                        replies[0]['scores']=replies[0]['scores'][:-1]
                        faults.append(1)
                    return replies
                engine._rpc=inject
                try:
                    gate=Stream(True)
                    primed=engine.submit_generation('warm up',1,sink=gate)
                    assert gate.first.wait(20)
                    try:
                        plain=engine.submit_generation(prompts[0],24)
                        sampled=engine.submit_generation(pattern,24,speculative_tokens=3,
                            temperature=.8,top_k=1 if fail else 8,top_p=.9,seed=17)
                    finally:
                        gate.go.set()
                    primed.result(20)
                    normal=plain.result(30)
                    result=sampled.result(30)
                    if not control:
                        assert result['speculation']['ordinary_rows']>0
                        if fail:
                            assert faults and result['speculation']['rollbacks']==1
                    return normal['token_ids'],result
                finally:
                    del engine._rpc
                    engine.config=cfg
            normal,control=check(True,control=True)
            first,sampled=check(False)
            second,repeated=check(False)
            third,recovered=check(True)
            write(folder/'checks.json',dict(normal=normal,control=control,first=first,sampled=sampled,
                  second=second,repeated=repeated,third=third,recovered=recovered))
            assert normal==first==second==third
            assert repeated['token_ids']==sampled['token_ids']
            assert recovered['token_ids']==control['token_ids']
            rec.update(sampled=sampled['speculation'],recovered=recovered['speculation'])
        write(folder/'service.json',rec)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__=='__main__':
    main(Path(sys.argv[1]))
