"""Single-graph cooperative scheduling against the original MTP archive."""
import json
import os
from pathlib import Path
import sys
import time
from threading import Event


class Sink:
    def __init__(self):
        self.first = Event()
        self.times = []

    def put(self, ids):
        self.times.append(time.monotonic())
        self.first.set()


def check(engine):
    text = 'Count from 1 to 100: 1, 2, 3,'
    def submit(n,sink,mtp):
        opts = dict(speculative_tokens=1) if mtp else {}
        return engine.submit_generation(text,n,sink=sink,**opts)
    control = submit(72,None,False).result(20)['token_ids']
    assert len(control)==72
    stream = Sink()
    begin = time.monotonic()
    long = submit(72,stream,True)
    assert stream.first.wait(10) and not long.done()
    tick = time.monotonic()
    short_sink = Sink()
    short = submit(6,short_sink,False).result(20)
    short_end = time.monotonic()
    assert not long.done() and short['token_ids']==control[:6]
    row = long.result(20)
    assert row['token_ids']==control and stream.times[-1]>short_end
    metrics = dict(first=stream.times[0]-begin,short_wait=short_sink.times[0]-tick,
        short_total=short_end-tick,total=stream.times[-1]-begin,
        max_gap=max(b-a for a,b in zip(stream.times,stream.times[1:])),
        short_finished_at=sum(x<=short_end for x in stream.times),spec=row['speculation'])
    stream = Sink()
    job = submit(72,stream,True)
    assert stream.first.wait(10) and job.cancel()
    assert submit(16,None,True).result(20)['token_ids']==control[:16]
    assert not engine._mtp.live and not engine._mtp.state.live and not engine.scheduler.has_work
    stats = engine.execution_stats()
    assert not stats['captures'] and stats['dropped']>0
    return dict(**metrics,replays=stats['replays'],cancelled=stats['dropped'],slots=stats['mtp']['slots'])


def main(out, phase, started):
    from ember.distributed.text_worker import TextWorker
    from ember.execution.text_protocol import TextConfig
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'load',
        str(out.parent/'mtp2/archive'),block_size=4,num_blocks=129,chunk_size=16,mtp=True)
    e = TextWorker(c)
    try:
        ready = time.monotonic()-started
        (out/(phase+'.ready')).touch()
        result = dict(ready=ready,**check(e))
        (out/(phase+'.json')).write_text(json.dumps(result,indent=2))
        print(result)
    finally:
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
