"""LOAD EP benchmark plus isolated routed teacher-forcing diagnostics."""
import json
import os
from pathlib import Path
import sys
import time
from experiments.extension_quality import benchmark


def profile(engine, text, path):
    ids = engine.tokenizer.encode(text,add_special_tokens=True)[:128]
    ranks = engine.expert_profile(ids)
    counts = ranks[0]['counts']
    assert all(row.pop('counts')==counts for row in ranks)
    model = engine.identity['model']
    assert all(sum(row)==len(ids)*model['num_experts_per_tok'] for row in counts)
    path.write_text(json.dumps(dict(model=model,counts=counts,tokens=ids)))
    width = len(ranks)
    size = model['num_experts']//width
    placement = getattr(engine.group_plan,'expert_slots',())
    loads = []
    for i,layer in enumerate(counts):
        physical = placement[i] if placement else range(len(layer))
        row = [0]*width
        for count,slot in zip(layer,physical):
            row[slot//size]+=count
        loads.append(row)
    assert all(sum(r)>0 for r in zip(*loads))
    return dict(tokens=len(ids),ranks=ranks,loads=loads,
                skew=sum(max(r) for r in loads)*width/sum(map(sum,loads)),
                worst=max(max(r)*width/sum(r) for r in loads))


def main(out, mode, started):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    base = Path(os.environ.get('EMBER_EP_ROOT',out.parent))
    model = base/'moe-int8'
    placed = 'placed' in out.name
    if placed and mode=='save':
        os.environ['EMBER_EXPERIMENTAL_EXPERT_PROFILE']=str(out.parent/os.environ['EMBER_PROFILE_RUN']/'calibration.json')
    archive = out/'archive'
    if mode=='recheck':
        archive = base/os.environ['EMBER_PROFILE_RUN']/'archive'
    cfg = ParallelConfig(model=str(model),world_size=2,mode='load' if mode=='recheck' else mode,archive=str(archive),
        max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=True,optimized=True,overlap_weight_loading=True)
    engine = DistributedEngine(cfg,log_dir=out/(mode+'-worker'))
    try:
        ready=time.monotonic()-started
        (out/(mode+'.ready')).touch()
        engine.tokenizer.eos_token_id=None
        ids=engine.generate('The capital of France is',8)['token_ids']
        result=dict(ready=ready,probe=ids)
        print('ready',ready,ids,flush=True)
        if mode!='save':
            assert ids==json.loads((archive.parent/'save.json').read_text())['probe']
            result.update(benchmark(engine,reset=True))
            result['placement']=engine.execution_stats()['expert_placement']
            assert (result['placement']=='profile')==placed
            if placed or mode=='recheck':
                ref=json.loads((base/os.environ['EMBER_PROFILE_RUN']/'load.json').read_text())
                result['matches']=[sum(x==y for x,y in zip(a,b)) for a,b in zip(result['ids'],ref['ids'])]
            print('steady',result['steady'],result.get('matches'),flush=True)
            result['calibration']=profile(engine,
                'Explain the following code and describe its complexity. '+
                'def count(xs):\n    seen = {}\n    for x in xs:\n        seen[x] = seen.get(x,0)+1\n    return seen\n'*5,
                out/'calibration.json')
            result['heldout']=profile(engine,
                'Paris, Berlin, Madrid and Rome are cities in Europe. Describe their histories. '+
                'Compare local food, art, architecture, languages, urban planning, education and culture. '*8,
                out/'heldout.json')
            for key in ('calibration','heldout'):
                d=result[key]
                print(key,d['skew'],d['worst'],d['ranks'],flush=True)
    finally:
        engine.close()
    stats=engine.execution_stats()
    result.update(captures=[r['cuda_capture_calls'] for r in stats['rank_final']],
                  preemptions=stats['kv_preemptions'])
    if mode!='save':
        assert not any(result['captures']) and not result['preemptions']
    (out/(mode+'.json')).write_text(json.dumps(result,indent=2))
    if (placed and mode=='load') or mode=='recheck':
        assert result['matches']==[64]*4,result['matches']


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
