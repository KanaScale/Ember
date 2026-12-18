"""INT8 base, two local replicas, replacement while the original version decodes."""
from pathlib import Path
from queue import Queue
import hashlib
import json
import sys
import time


def main(folder, mode, started):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.dp_engine import DataParallelEngine
    from ember.weights.graph_lora import prepare_layout
    model = folder.parents[1]/'precision-20261216/int8'
    left,right = [folder.parent/x for x in ('left','right')]
    layout = prepare_layout(model,{'a':left,'spare':right})
    config = ParallelConfig(model=str(model),world_size=1,mode=mode,archive=str(folder/'archive'),
            max_batch=4,max_context=256,num_blocks=80,block_size=16,prefill_chunk_size=32,
            optimized=True,decode_fastpath=True,attention='flashinfer',operator_resources=True,
            activation_arena=True,overlap_weight_loading=True,lora_graph=layout)
    engine = DataParallelEngine(config,2,lora_adapters={'a':left},log_dir=folder/(mode+'-worker'))
    try:
        ready = time.monotonic()-started
        print('ready',ready,flush=True)
        (folder/(mode+'.ready')).touch()
        prompt='The capital of France is'
        for r in engine.replicas:
            r.tokenizer.eos_token_id = None
        def pair(alias,limit=16):
            rows = engine.submit_many([prompt,prompt],limit,adapter=alias)
            a,b = [f.result()['token_ids'] for f in rows]
            assert a==b
            return a
        plain = pair(None)
        original = pair('a',64)
        first = Queue()
        live = engine.submit_generation(prompt,64,sink=first,adapter='a')
        first.get(timeout=20)
        assert not live.done()
        result = engine.replace_adapter('a',right)
        assert len({(r['digest'],r['slot']) for r in result})==1
        assert live.result()['token_ids']==original
        engine.collect_adapters()
        new = pair('a')
        print('outputs',plain[:4],original[:4],new[:4],flush=True)
        assert new!=original[:16] and pair(None)==plain
        assert not engine._versions.report()['retired']
        engine.replace_adapter('a',left)
        engine.collect_adapters()
        assert pair('a',64)==original
        def wave():
            rows = engine.submit_many([prompt]*8,32,adapter=[None,None,'a','a']*2)
            return [r.result()['token_ids'] for r in rows]
        control=wave()
        assert all(row[:16]==(original[:16] if i%4>=2 else plain) for i,row in enumerate(control))
        begin=time.monotonic()
        for _ in range(4):
            assert wave()==control
        seconds=time.monotonic()-begin
        stats=engine.execution_stats()
        rec=dict(ready=ready,plain=plain,original=original,replacement=new,versions=stats['adapter_versions'],
            seconds=seconds,tps=4*sum(map(len,control))/seconds,
            output=hashlib.sha256(json.dumps(control).encode()).hexdigest(),
            replicas=[dict(digests=r['lora_adapters'],slots=r['lora_slots'],preemptions=r['kv_preemptions'])
                      for r in stats['replicas']])
        assert rec['replicas'][0]==rec['replicas'][1]
        if mode=='load':
            old=json.loads((folder/'save.json').read_text())
            assert all(rec[k]==old[k] for k in ('plain','original','replacement','output'))
        print(rec['versions'],rec['tps'])
    finally:
        engine.close()
    rec['replays']=[r['rank_final'][0]['lora_replays'] for r in engine.execution_stats()['replicas']]
    rec['captures']=[r['rank_final'][0]['cuda_capture_calls'] for r in engine.execution_stats()['replicas']]
    assert all(rec['replays']) and (mode=='save' or not any(rec['captures']))
    (folder/(mode+'.json')).write_text(json.dumps(rec,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
