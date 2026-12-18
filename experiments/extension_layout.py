"""One hybrid configuration per allocation. Compare fresh processes on h20."""
import json
import os
from pathlib import Path
import sys
import time

from experiments.extension_fair import Sink


def main(out, phase, started):
    from ember.execution.text_protocol import TextConfig
    from ember.distributed.text_worker import TextWorker
    save = phase=='save'
    tp = len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    fixture = Path(os.environ.get('EMBER_HYBRID_RUN',out))
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'save' if save else 'load',
                   str(fixture/'archive'),block_size=4,num_blocks=129,chunk_size=16,mtp=True,tp_size=tp)
    if out.name.startswith('ctx'):
        from dataclasses import replace
        c = replace(c,max_context=8192,block_size=16,num_blocks=2049,mtp=False,
                    context_bucket=512 if 'page' in out.name and save else 0)
    engine = TextWorker(c)
    try:
        ready = time.monotonic()-started
        (out/(phase+'.ready')).touch()
        prompts = ['Count the numbers from one to one hundred: 1, 2, 3, 4,',
                   'Repeat: red blue green '*3,'Count from 1 to 100: 1, 2, 3,',
                   'Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, '*2]
        limits = (64,72,80,88)
        if c.max_context>128:
            prompts[0] = 'Count the numbers from one to one hundred: '*32 + prompts[0]
        opts = dict(speculative_tokens=1) if c.mtp and phase!='plain' else {}
        def wave():
            sinks = [Sink() for _ in prompts]
            begin = time.monotonic()
            jobs = [engine.submit_generation(p,n,sink=s,**opts)
                    for p,n,s in zip(prompts,limits,sinks)]
            ids = [f.result(90)['token_ids'] for f in jobs]
            seconds = time.monotonic()-begin
            assert tuple(map(len,ids))==limits, list(map(len,ids))
            ticks = sorted(t for s in sinks for t in s.times)
            assert max(s.times[0] for s in sinks)<ticks[63]<ticks[191]<min(s.times[-1] for s in sinks)
            return ids,seconds,ticks[191]-ticks[63],sum(s.times[0]-begin for s in sinks)/4
        ref = wave()[0]
        rows = [] if save else [wave() for _ in range(3)]
        assert all(r[0]==ref for r in rows)
        s = engine.execution_stats()
        assert not s['preemptions'] and save==bool(s['captures'])
        rec = dict(ready=ready,config=vars(c),ids=ref,stats=s)
        if not save:
            rec.update(tps=384/sum(r[2] for r in rows),overall=3*sum(limits)/sum(r[1] for r in rows),
                       ttft=sum(r[3] for r in rows)/3)
        print({k:v for k,v in rec.items() if k not in ('ids','config','stats')},flush=True)
        if c.max_context>128:
            long = prompts[0]*2
            assert len(engine.tokenizer.ids(long))>512
            rec['long'] = engine.submit_generation(long,16).result()['token_ids']
            sink=Sink()
            cancelled=engine.submit_generation(long,64,sink=sink)
            assert sink.first.wait(20) and cancelled.cancel()
            assert engine.submit_generation(long,16).result()['token_ids']==rec['long']
            rec['end_buckets']=engine.execution_stats()['buckets']
            if not save:
                assert rec['long']==json.loads((fixture/'save.json').read_text())['long']
        (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
        if not save:
            assert ref==json.loads((fixture/'save.json').read_text())['ids']
    finally:
        engine.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
