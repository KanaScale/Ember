"""LoRA graph SAVE and controlled cross-process LOAD verification on h20."""
from pathlib import Path
import sys

from experiments.startup_fairness import RUNS, clock, read, write
from experiments.service_extensions import ADAPTERS


def verify(engine, folder, version):
    import hashlib, json
    from concurrent.futures import CancelledError
    from queue import SimpleQueue
    from ember.execution.startup import import_snapshot
    root = folder.parent
    reference = read(root/'native-p14f-service/service.json')['result']['lora']
    prompt = read(folder/'prompts.json')[0]
    aliases = (None,None,'left','left','left','right','right','right')
    checks = []
    saved = read(root/('native-'+version[:4]+'-save')/'engine.json')
    for rank,old in zip(engine.rank_startup,saved['rank_startup'],strict=True):
        cur = rank['stages']
        assert cur['lora_graph']==old['stages']['lora_graph']
        assert 'ember.weights.lora_kernel' not in cur['imports']['ready']['loaded']
        assert cur['adapters']['digests']==reference['plans'][0]['digests']
        checks.append(cur['lora_graph'])
    assert not import_snapshot()['loaded'].count('torch')
    assert engine._adapter_slots=={'right':1,'left':2}
    control = version.endswith('control')
    if control:
        engine._adapter_slots = None

    def prime():
        engine.trim_kv_cache()
        for alias in (None,*ADAPTERS):
            engine.generate(prompt,1,adapter=alias)

    def cohort(keys, count):
        ticks = []
        class Sink:
            def put(self, ids):
                ticks.append(clock())
        futures = engine.submit_many([prompt]*len(keys),count,adapter=keys,
                                     stream_sinks=[Sink() for _ in keys])
        rows = [f.result(120)['token_ids'] for f in futures]
        assert len(ticks)==count*len(keys) and all(len(row)==count for row in rows)
        if count==16:
            return rows
        begin,end = ticks[64*8-1],ticks[192*8-1]
        return dict(begin=begin,end=end,concurrency=8,tokens=1024,tps=1024e9/(end-begin),rows=rows,
                    output=hashlib.sha256(json.dumps(rows).encode()).hexdigest())

    def compare(tag,rows,ref):
        mismatches = []
        for i,(a,b) in enumerate(zip(rows,ref,strict=True)):
            for j,(x,y) in enumerate(zip(a,b,strict=True)):
                if x!=y:
                    mismatches.append((i,j,x,y))
                    break
        write(folder/(tag+'.json'),dict(rows=rows,first_difference=mismatches))
        print(tag, 'first difference per row',mismatches,flush=True)
        return mismatches

    t = clock()
    cold = cohort(tuple(reversed(aliases)),16)
    first = (clock()-t)/1e9
    cold_diff = compare('cold',cold,[x['token_ids'] for x in reference['cold']])
    prime()
    warm = cohort(aliases,16)
    warm_diff = compare('warm',warm,[x['token_ids'] for x in reference['mixed_scores']])
    assert not warm_diff, 'warmed rows differ'
    prime()
    active = cohort(aliases,256)
    write(folder/'active.json',active)
    diff = compare('full',active['rows'],reference['adapters']['rows'])
    prime()
    plain = cohort((None,)*8,256)
    base_diff = compare('base',plain['rows'],reference['base']['rows'])
    # Check slot reuse, a padded bucket and a live departure.
    saved_slots = engine._adapter_slots
    def short_run():
        prime()
        return cohort(('left',None,'right','left','right'),16)
    engine._adapter_slots = None
    expected = short_run()
    engine._adapter_slots = saved_slots
    padded_diff = compare('pad',short_run(),expected)
    prime()
    sink = SimpleQueue()
    a,b,c = engine.submit_many([prompt]*3,64,adapter=['right',None,'left'],stream_sinks=[sink,None,None])
    sink.get(timeout=15)
    a.abort()
    assert isinstance(a.exception(30),CancelledError)
    survivors = [b.result(30)['token_ids'],c.result(30)['token_ids']]
    assert not engine.scheduler.has_work and not engine.scheduler.preemptions
    assert not (engine._sampling or engine._futures or engine._pending_decode)
    assert not (diff or base_diff or padded_diff or cold_diff)
    write(folder/'service.json',dict(verified=True,control=control,cold16_seconds=first,
          checks=checks,slots=saved_slots,active=active,base=plain,survivors=survivors))
    print('active',active['tps'],'base',plain['tps'],'cold',first,flush=True)


def main(folder, version):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    saving = cfg.mode=='save'
    # Different names/order at LOAD are intentional. Only the layout survives SAVE.
    adapters = None if saving else dict(reversed(tuple(ADAPTERS.items())))
    engine = DistributedEngine(cfg,lora_adapters=adapters)
    try:
        start = clock()
        write(folder/'marks.json',dict(ready=start))
        engine.tokenizer.eos_token_id = None
        assert cfg.lora_graph
        if saving:
            ids = engine.generate(read(folder/'prompts.json')[0],32)['token_ids']
            write(folder/'save.json',dict(tokens=ids,layout=cfg.lora_graph))
        else:
            verify(engine,folder,version)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
