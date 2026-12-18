"""Compare direct traffic and routed traffic on identical pairs, then kill our own rank."""
import json
import os
from pathlib import Path
import sys
import time
from experiments.extension_fair import Sink


def main(out,phase,started):
    from ember.distributed.replica_pool import ReplicaPool
    from ember.execution.text_protocol import TextConfig
    fixture = Path(os.environ['EMBER_HYBRID_RUN'])
    cfg = TextConfig(**dict(json.loads((fixture/'load.json').read_text())['config'],
                            max_inflight_requests=4,max_inflight_tokens=4096))
    pool = ReplicaPool(cfg,2,cache_aware=True)
    try:
        ready=time.monotonic()-started
        (out/(phase+'.ready')).touch()
        prompts=['Count the numbers from one to one hundred: 1, 2, 3, 4,',
                 'Repeat: red blue green '*3,'Count from 1 to 100: 1, 2, 3,',
                 'Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, '*2]
        def wave():
            sinks=[Sink() for _ in prompts]
            t=time.monotonic()
            jobs=[(pool.replicas[i%2] if phase=='fixed' else pool).submit_generation(p,64,sink=sinks[i])
                  for i,p in enumerate(prompts)]
            ids=[j.result(60)['token_ids'] for j in jobs]
            ticks=sorted(t for s in sinks for t in s.times)
            assert all(len(s.times)==64 and s.times[0]<ticks[63]<ticks[191]<s.times[-1] for s in sinks)
            return ids,ticks[191]-ticks[63],sum(s.times[0]-t for s in sinks)/4
        ref=wave()[0]
        rows=[wave() for _ in range(3)]
        assert all(r[0]==ref for r in rows)
        stats=pool.execution_stats()
        assert all(not r['captures'] and not r['preemptions'] for r in stats['replicas'])
        rec=dict(ready=ready,ids=ref,tps=384/sum(r[1] for r in rows),ttft=sum(r[2] for r in rows)/3,stats=stats)
        if phase=='routed':
            assert ref==json.loads((out/'fixed.json').read_text())['ids']
            sink=Sink()
            job=pool.submit_generation(prompts[0],64,sink=sink)
            assert sink.first.wait(5) and job.cancel()
            sink=Sink()
            job=pool.submit_generation(prompts[1],64,sink=sink)
            assert sink.first.wait(5)
            index=pool.membership()['pending'].index(1)
            start=time.monotonic()
            pool.replicas[index]._processes[0].terminate()
            try:
                job.result(15)
            except (EOFError,RuntimeError,ConnectionError) as error:
                rec['fault']=type(error).__name__
            else:
                raise AssertionError('incomplete stream unexpectedly succeeded')
            n=len(sink.times)
            survivor=Sink()
            assert pool.submit_generation(prompts[1],32,sink=survivor).result(15)['token_ids']==ref[1][:32]
            rec.update(delivered=n,failover=survivor.times[0]-start)
            while not pool.membership()['repairs'][index]:
                assert not pool.membership()['errors'] and time.monotonic()-start<40,pool.membership()
                time.sleep(.02)
            assert len(sink.times)==n and pool.replicas[index].generate(prompts[0],32)['token_ids']==ref[0][:32]
            rec.update(repaired=time.monotonic()-start,membership=pool.membership())
        print({k:v for k,v in rec.items() if k not in ('ids','stats')},flush=True)
        (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
    finally:
        pool.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
