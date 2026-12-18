"""Compare only like-for-like LOADs, keeping adapter factors and prompt tokens fixed."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time


def diff(a,b):
    assert a['inputs']==b['inputs'] and a['adapter']==b['adapter']
    rows = []
    for i,(x,y) in enumerate(zip(a['answers'],b['answers'],strict=True)):
        assert x['gold']==y['gold'] and x['question']==y['question']
        if x['tokens']!=y['tokens']:
            pos = next((j for j,(u,v) in enumerate(zip(x['tokens'],y['tokens'])) if u!=v),
                       min(len(x['tokens']),len(y['tokens'])))
            rows.append(dict(i=i,first=pos,before=x['correct'],after=y['correct']))
    return dict(before=a['score'],after=b['score'],changed=rows,
                gains=sum(r['after'] and not r['before'] for r in rows),
                losses=sum(r['before'] and not r['after'] for r in rows))


def benchmark(engine, adapter=None, *, reset=False):
    prompts = ['The capital of France is','What is 2+2?','Count to ten:', 'Hello, my name is']
    def wave():
        if reset:
            engine.trim_kv_cache()
        ticks = []
        class Sink:
            def put(self,ids):
                ticks.append(time.monotonic())
        begin = time.monotonic()
        jobs = engine.submit_many(prompts,64,adapter=adapter,stream_sinks=[Sink() for _ in prompts])
        ids = [f.result(90)['token_ids'] for f in jobs]
        end = time.monotonic()
        assert len(ticks)==256 and all(len(x)==64 for x in ids)
        return ids,end-begin,ticks[191]-ticks[63],ticks[0]-begin
    control = wave()[0]
    runs = [wave() for _ in range(3)]
    if not all(r[0]==control for r in runs):
        for i,r in enumerate(runs):
            print('first difference',i,[next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
                for x,y in zip(control,r[0])],flush=True)
        raise AssertionError('nonrepeatable generation')
    return dict(ids=control,steady=384/sum(r[2] for r in runs),overall=768/sum(r[1] for r in runs),
                first=sum(r[3] for r in runs)/3)


def evaluate(engine, alias):
    from experiments.precision_checks import questions, leading_integer
    items = list(questions())
    prompts = ['<|im_start|>user\nReturn only the integer answer. '+q+
               '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' for _,q,_ in items]
    inputs = [engine.tokenizer.encode(p,add_special_tokens=True) for p in prompts]
    rows = []
    for start in range(0,len(inputs),4):
        jobs = engine.submit_token_ids(inputs[start:start+4],8,adapter=alias)
        for j,f in enumerate(jobs):
            r = f.result(120)
            op,q,gold = items[start+j]
            rows.append(dict(op=op,question=q,gold=gold,text=r['text'],tokens=r['token_ids'],
                             correct=leading_integer(r['text'])==gold))
    return dict(inputs=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
                answers=rows,score=sum(r['correct'] for r in rows))


def main(out, mode, started):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    j = out.parent
    lora = 'lora' in out.name
    quant = 'int8' in out.name
    alias,adapters,layout,digest = None,None,None,None
    if lora:
        from ember.weights.graph_lora import prepare_layout
        import torch
        from safetensors.torch import load_file
        model = j.parent/('precision-20261216/int8' if quant else 'p02-20261212/Qwen3-32B')
        path = j/'left' if quant else j.parent/'service-20261217/lora-left'
        alias,adapters = 'a',{'a':path}
        layout = prepare_layout(model,adapters)
        h = hashlib.sha256()
        for k,v in sorted(load_file(path/'factors.safetensors').items()):
            h.update(k.encode()+v.view(torch.uint8).numpy().tobytes())
        h.update(str(json.loads((path/'plan.json').read_text())['scale']).encode())
        digest = h.hexdigest()
    else:
        model = j/'moe-int8' if quant else Path(os.environ['M'])/'Qwen3-30B-A3B'
    cfg = ParallelConfig(model=str(model),world_size=1,mode=mode,archive=str(out/'archive'),
        max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=True,optimized=True,overlap_weight_loading=True,
        operator_resources=lora,activation_arena=lora,lora_graph=layout)
    e = DistributedEngine(cfg,log_dir=out/(mode+'-worker'),lora_adapters=adapters)
    try:
        ready = time.monotonic()-started
        print('ready',ready,flush=True)
        (out/(mode+'.ready')).touch()
        e.tokenizer.eos_token_id = None
        ids = e.submit_many(['The capital of France is'],8,adapter=alias)[0].result()['token_ids']
        rec = dict(ready=ready,adapter=digest,model=str(model),probe=ids)
        if mode=='load':
            assert ids==json.loads((out/'save.json').read_text())['probe']
            rec.update(evaluate(e,alias))
            if alias:
                rec['base']=evaluate(e,None)
            rec.update(benchmark(e,alias,reset=bool(alias)))
            print('score',rec['score'],'base',rec.get('base',{}).get('score'),
                  'steady',rec['steady'],'overall',rec['overall'],flush=True)
    finally:
        e.close()
    stats = e.execution_stats()
    rec.update(captures=stats['rank_final'][0]['cuda_capture_calls'],preemptions=stats['kv_preemptions'])
    if mode=='load':
        assert not rec['captures'] and not rec['preemptions']
    (out/(mode+'.json')).write_text(json.dumps(rec,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
