"""Two disjoint resident TP4 releases, using the same public adapter alias."""
import json
import os
from pathlib import Path
import sys
import time
from experiments.extension_fair import Sink


def main(out,phase,start):
    from ember.distributed.releases import ReleasePool
    from ember.distributed.config import ParallelConfig
    d=out.parents[1]/'service-20261217'
    c=ParallelConfig(**json.loads((d/'native-p15c-service/config.json').read_text()))
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    pool=ReleasePool()
    prompt='The capital of France is'
    receipts={}
    def stage(tag,group):
        t=time.monotonic()
        def probe(e):
            e.tokenizer.eos_token_id=None
            answer=e.generate(prompt,16,adapter='current')['token_ids']
            assert not any(r['cuda_capture_calls'] for r in e.rank_startup)
            receipts[tag]=dict(output=answer,ready=time.monotonic()-t,
                               digest=e.execution_stats()['lora_adapters']['current'],
                               workers=e.startup_stages['worker_pids'])
            return len(answer)==16 and answer[0]==12095
        pool.stage_resident(tag,c,group,probe,log_dir=out,lora_adapters={'current':d/('lora-'+tag)})
        print(tag,receipts[tag],flush=True)
    def submit(n,sink=None):
        return pool.submit_generation(prompt,n,adapter='current',sink=sink)
    try:
        stage('left',devices[:4])
        pool.publish('left')
        (out/'load.ready').touch()
        first=time.monotonic()-start
        control=submit(96).result(30)['token_ids']
        stage('right',devices[4:])
        assert receipts['left']['digest']!=receipts['right']['digest']
        assert receipts['left']['output']!=receipts['right']['output']
        sink=Sink()
        old=submit(96,sink)
        assert sink.first.wait(10) and not old.done()
        t=time.monotonic()
        pool.publish('right')
        switch=time.monotonic()-t
        fresh=Sink()
        new=submit(16,fresh)
        assert fresh.first.wait(10)
        ttft=fresh.times[0]-t
        assert new.result(10)['token_ids']==receipts['right']['output']
        first_complete=time.monotonic()-t
        assert old.result(30)['token_ids']==control and len(sink.times)==96
        assert old.release_number!=new.release_number
        assert pool.rollback()=='left'
        assert submit(16).result()['token_ids']==control[:16]
        pool.publish('right')
        pool.quarantine('right','injected health failure')
        t=time.monotonic()
        assert submit(16).result()['token_ids']==control[:16]
        fallback=time.monotonic()-t
        state=pool.execution_stats()
        assert state['fallbacks']==1 and all(not r['pending'] for r in state['generations'].values())
        pool.retire('right')
        assert submit(16).result()['token_ids']==control[:16]
        result=dict(first=first,receipts=receipts,state=state,switch=switch,ttft=ttft,
                    complete=first_complete,fallback=fallback,old_tokens=len(sink.times),
                    max_gap=max(y-x for x,y in zip(sink.times,sink.times[1:])),
                    overlapping=fresh.times[0]<sink.times[-1])
        print(result,flush=True)
        (out/'load.json').write_text(json.dumps(result,indent=2))
    finally:
        pool.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
