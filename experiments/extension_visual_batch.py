"""Three image requests plus one text request arriving in the same scheduling turn."""
import json, os, sys, time
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from experiments.extension_fair import Sink


def main(out,phase,started):
    from ember.distributed.text_worker import TextWorker
    from ember.execution.text_protocol import TextConfig
    tp=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    os.environ['EMBER_VISION_BATCH']='1' if tp>1 or phase in ('batch','together') else '0'
    os.environ['EMBER_VISION_TEXT_FIRST']='1' if tp>1 or phase in ('batch','fair') else '0'
    archive=out.parents[1]/'text-tasks-20261217/vision2/vision/archive'
    if tp>1:
        archive=Path(os.environ.get('EMBER_HYBRID_RUN',out))/'archive'
    c=TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',256,4,'save' if phase=='save' else 'load',str(archive),
        context_bucket=int(os.environ.get('EMBER_TEST_SHORT','0')) if phase=='save' else 0,
        tp_size=tp,vision_placement='replicate' if phase=='replicate' else 'owner',
        block_size=4,num_blocks=257,chunk_size=32,vision_cache_mib=0,vision_token_budget=192)
    e=TextWorker(c)
    try:
        ready=time.monotonic()-started
        (out/(phase+'.ready')).touch()
        from experiments.dynamic_reference import question
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        e.stop_tokens=SimpleNamespace(ids=())
        def wave(index,cancel=False):
            def color(name):
                data=BytesIO()
                meta=PngInfo()
                meta.add_text('wave',str(index))
                Image.new('RGB',(256,256),name).save(data,format='PNG',pnginfo=meta)
                return data.getvalue()
            red,blue=color('red'),color('blue')
            sinks=[Sink() for _ in range(4)]
            pause,go=Event(),Event()
            class Gate:
                def put(self,ids):
                    pause.set()
                    assert go.wait(10)
            gate=e.submit_generation('warm up',1,sink=Gate())
            assert pause.wait(10)
            try:
                jobs=[e.submit_images(question(1),[im],32,sink=s) for im,s in zip([red,blue,red],sinks)]
                jobs.append(e.submit_generation('The capital of France is',32,sink=sinks[-1]))
            finally:
                begin=time.monotonic()
                go.set()
            gate.result()
            if cancel:
                assert sinks[0].first.wait(10) and jobs[0].cancel()
                assert 'red' in jobs[2].result()['text'].lower()
                jobs[1].result()
                jobs[3].result()
                return
            rows=[f.result(60) for f in jobs]
            elapsed=time.monotonic()-begin
            ids=[r['token_ids'] for r in rows]
            ticks=sorted(t for s in sinks for t in s.times)
            assert all(len(r)==32 for r in ids)
            print('active range',max(ticks.index(s.times[0]) for s in sinks),min(ticks.index(s.times[-1]) for s in sinks),flush=True)
            assert max(s.times[0] for s in sinks)<ticks[31]<ticks[95]<min(s.times[-1] for s in sinks)
            print([r['text'][:12] for r in rows],flush=True)
            assert ids[0]==ids[2] and ids[-1][0]==11751
            assert all(color in r['text'].lower()[:12] for color,r in zip(('red','blue'),rows))
            text=sinks[-1].times
            return dict(ids=ids,elapsed=elapsed,steady=ticks[95]-ticks[31],
                        first=text[0]-begin,gaps=[b-a for a,b in zip(text,text[1:])],gap=max(b-a for a,b in zip(text,text[1:])))
        ref=wave(0)['ids']
        runs=[wave(i) for i in (1,2,3)]
        assert all(r['ids']==ref for r in runs)
        stats=e.execution_stats()
        vision=stats['vision']
        print(vision,flush=True)
        assert vision['encoder_calls']==(4 if e._vision.batching else 12)
        assert bool(stats['captures'])==(phase=='save') and not stats['preemptions'] and not vision['active_tokens']
        source=archive.parent/'save.json' if tp>1 else out/'serial.json'
        baseline=json.loads(source.read_text())['ids'] if phase not in ('serial','save') else ref
        matches=[sum(a==b for a,b in zip(x,y)) for x,y in zip(ref,baseline)]
        print('matches',matches,flush=True)
        if phase=='batch' or tp>1:
            assert matches==[32]*4
        wave(4,True)
        assert not e._vision.active
        pair=[]
        if tp>1:
            from experiments.dynamic_reference import examples
            a,b=examples()
            for imgs,color in (([a,b],'red'),([b,a],'blue')):
                row=e.submit_images(question(2),imgs,4).result()
                assert color in row['text'].lower()
                pair.append(row['token_ids'])
            if phase!='save':
                assert pair==json.loads(source.read_text())['pair']
        result=dict(ready=ready,pair=pair,ids=ref,matches=matches,vision=vision,preemptions=stats['preemptions'],captures=stats['captures'],
                    tps=192/sum(r['steady'] for r in runs),overall=384/sum(r['elapsed'] for r in runs),
                    ttft=sum(r['first'] for r in runs)/3,gaps=[r['gaps'] for r in runs],gap=max(r['gap'] for r in runs))
        if os.environ.get('EMBER_TEST_SHORT'):
            old=json.loads((out.parents[1]/'compose-20261218/vision2/owner.json').read_text())
            assert old['ids']==ref and old['pair']==pair
            # End exactly on a page boundary, then cross from short to full context.
            ids=e.tokenizer.ids('One two three four '*60)[:145]
            before=e.execution_stats()['hits']
            e.submit_generation(ids[:128],1).result()
            first=e.submit_generation(ids,8).result()['token_ids']
            hits=e.execution_stats()['hits']-before
            assert hits>=128, hits
            result.update(resumed=first,prefix_hits=hits,buckets=e.execution_stats()['buckets'])
            if phase!='save':
                assert first==json.loads(source.read_text())['resumed']
        print({k:v for k,v in result.items() if k not in ('ids','gaps')})
        (out/(phase+'.json')).write_text(json.dumps(result,indent=2))
    finally:
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
