"""Same-archive C4 comparison. Measure only the interval with four live streams."""
import json
import os
from pathlib import Path
import sys
import time
from experiments.extension_fair import Sink, check


def main(out, phase, started):
    from ember.distributed.text_worker import TextWorker
    from ember.execution.text_protocol import TextConfig
    check_mode=os.environ.get('EMBER_TASK_CHECK','mtp')
    tp=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    mtp = phase!='control' and check_mode=='mtp'
    sampling=phase!='control' and check_mode=='sample'
    baseline=Path(os.environ['EMBER_HYBRID_RUN']) if 'EMBER_HYBRID_RUN' in os.environ else out.parents[1]/'text-tasks-20261217/batch2/hybrid'
    archive=(baseline if phase in ('control','draw') else out)/'archive'
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'save' if phase=='save' else 'load',
                   str(archive),block_size=4,num_blocks=129,chunk_size=16,mtp=mtp,tp_size=tp,task_sampling=sampling)
    engine = TextWorker(c)
    try:
        ready = time.monotonic()-started
        (out/(phase+'.ready')).touch()
        if tp==1:
            import torch
            torch.cuda.reset_peak_memory_stats()
        prompts = ['Count the numbers from one to one hundred: 1, 2, 3, 4,',
                   'Repeat: red blue green '*3,'Count from 1 to 100: 1, 2, 3,',
                   'Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, '*2]
        limits = (64,72,80,88)
        options = dict(speculative_tokens=1) if mtp and phase in ('load','save') else {}
        if phase=='draw':
            from types import SimpleNamespace
            engine.stop_tokens=SimpleNamespace(ids=())
            options=dict(temperature=.8,seed=41,top_k=16,top_p=.9)
        def wave(opts=options):
            sinks = [Sink() for _ in prompts]
            begin = time.monotonic()
            jobs = [engine.submit_generation(p,n,sink=s,**opts)
                    for p,n,s in zip(prompts,limits,sinks)]
            rows = [f.result(60) for f in jobs]
            end = time.monotonic()
            ids = [r['token_ids'] for r in rows]
            assert tuple(map(len,ids))==limits, list(map(len,ids))
            ticks = sorted(t for s in sinks for t in s.times)
            assert max(s.times[0] for s in sinks)<ticks[63]<ticks[191]<min(s.times[-1] for s in sinks)
            return dict(ids=ids,seconds=end-begin,steady=ticks[191]-ticks[63],
                        first=[s.times[0]-begin for s in sinks],
                        tpot=[(s.times[-1]-s.times[0])/(len(s.times)-1) for s in sinks],
                        stats=[r.get('speculation') for r in rows])
        warm = wave()
        rows = [wave() for _ in range(3)]
        assert all(r['ids']==warm['ids'] for r in rows)
        s = engine.execution_stats()
        assert not s['preemptions'] and (phase=='save')==bool(s['captures'])
        rec = dict(ready=ready,config=vars(c),ids=warm['ids'],proposals=warm['stats'],
                   tps=3*128/sum(r['steady'] for r in rows),
                   overall=3*sum(limits)/sum(r['seconds'] for r in rows),
                   ttft=sum(sum(r['first']) for r in rows)/12,
                   tpot=sum(sum(r['tpot']) for r in rows)/12,
                   allocated=torch.cuda.max_memory_allocated()/2**20 if tp==1 else None,captures=s['captures'],
                   preemptions=s['preemptions'],buckets=s['buckets'])
        if phase=='draw':
            ref=json.loads((baseline/'load.json').read_text())
            assert warm['ids'][0][:16]==ref['sampled']
            rec['options']=options
        elif phase!='control':
            ref = json.loads((out/'control.json').read_text())
            rec['matches'] = [sum(a==b for a,b in zip(x,y)) for x,y in zip(rec['ids'],ref['ids'])]
        print({k:v for k,v in rec.items() if k not in ('ids','config','proposals')},flush=True)
        (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
        if phase=='draw':
            # Other rows may be cancelled without consuming the survivor's RNG.
            sink=Sink()
            job=engine.submit_generation(prompts[0],64,sink=sink,**options)
            peer=engine.submit_generation(prompts[0],64,**options)
            assert sink.first.wait(5) and job.cancel()
            assert peer.result()['token_ids']==warm['ids'][0]
        if sampling and phase!='draw':
            def mixed():
                opts=dict(temperature=.8,seed=41,top_k=16,top_p=.9,logprobs=3)
                sampled=engine.submit_generation(prompts[0],16,**opts)
                normal=engine.submit_generation(prompts[1],16)
                assert normal.result()['token_ids']==warm['ids'][1][:16]
                result=sampled.result()
                assert len(result['logprobs'])==16
                assert all(r['token_id']==i and len(r['top_logprobs'])==3 for r,i in zip(result['logprobs'],result['token_ids']))
                return result['token_ids']
            rec['sampled']=mixed()
            assert mixed()==rec['sampled']
            if phase=='load':
                assert rec['sampled']==json.loads((out/'save.json').read_text())['sampled']
            assert rec['ids']==ref['ids']
            (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
        if phase=='load' and mtp:
            assert s['buckets'].get(16,0)>0
            rec['fair'] = check(engine)
            if tp==1:
                opt = dict(speculative_tokens=1,temperature=.8,seed=41,top_k=16,top_p=.9)
                draw = engine.submit_generation(prompts[0],16,**opt).result()
                rec['sampled'] = dict(**engine.execution_stats()['mtp'],stats=draw['speculation'])
                assert engine.submit_generation(prompts[0],16,**opt).result()==draw
            else:
                assert rec['ids']==ref['ids']
            rec['same_save'] = rec['ids']==json.loads((out/'save.json').read_text())['ids']
            (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
            assert rec['same_save']
    finally:
        engine.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
