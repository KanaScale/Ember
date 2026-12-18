"""Qwen3 MoE independent attention group validation on h20."""
import json
import os
from pathlib import Path
import sys
import time
from experiments.extension_quality import benchmark


def main(out,mode,started):
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    root=out.parent.parent/'extensions-20261218'
    shared='shared' in out.name
    fixture=Path(os.environ.get('EMBER_HYBRID_RUN',out))
    legacy='legacy' in out.name
    model=root/'moe-int8'
    if out.name.startswith('sharedalias'):
        from ember.models.adapter import register_model
        register_model('audit_experts','ember.models.adapter:Qwen3MoeEPAdapter',revision='1')
        model=out.parent/'alias-model'
    config=ParallelConfig(str(model),world_size=2 if legacy else 4,
        attention_tp_size=0 if legacy else 2,mode=mode,archive=str(fixture/'archive'),
        ep_attention_dp=not (shared or legacy),ep_decode_relay=not (shared or legacy),
        max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=legacy,optimized=True,overlap_weight_loading=True)
    engine=DistributedEngine(config,log_dir=out/(mode+'-worker'))
    try:
        ready=time.monotonic()-started
        (out/(mode+'.ready')).touch()
        engine.tokenizer.eos_token_id=None
        ids=engine.generate('The capital of France is',8)['token_ids']
        result=dict(ready=ready,probe=ids,layout=vars(engine.layout))
        print('ready',ready,ids,flush=True)
        if mode=='load':
            ref=json.loads((fixture/'save.json').read_text())
            assert ids==ref['probe']
            result.update(benchmark(engine,reset=True))
            for name,file in [('ep2',root/'p50plain/load.json'),('shared',out.parent/'shared/load.json')]:
                if file.exists():
                    target=json.loads(file.read_text())
                    result[name]=[sum(x==y for x,y in zip(a,b,strict=True)) for a,b in zip(result['ids'],target['ids'],strict=True)]
            if not legacy:
                checked=engine._diagnostic('validate',owner_trace=True)
                result['traffic']=[x['traffic'] for x in checked]
                assert all(r['max_absolute_error']==0 for rank in checked for r in rank['graphs'])
                if not shared:
                    assert len({t['all_rows'] for t in result['traffic']})==1
        if (mode=='load' and (out.parent/'shared/load.json').exists() and
                (root/'p50plain/load.json').exists()):
            old=json.loads((root/'p50plain/load.json').read_text())['ids'][1]
            new=json.loads((out.parent/'shared/load.json').read_text())['ids'][1]
            if old!=new:
                first=next(i for i,(x,y) in enumerate(zip(old,new)) if x!=y)
                ids=engine.tokenizer.encode('What is 2+2?',add_special_tokens=True)+old[:first]
                reports=engine.teacher_logits(ids)
                values=reports[0]['logits']
                assert all(r['logits']==values for r in reports)
                result['boundary']=dict(position=first,old=old[first],new=new[first],
                    scores=[values[old[first]],values[new[first]]],top=max(range(len(values)),key=values.__getitem__))
    finally:
        engine.close()
    stats=engine.execution_stats()
    result.update(capability=stats['task_capability'],experts=stats['experts'],captures=[r['cuda_capture_calls'] for r in stats['rank_final']],
        replays=[r['graph_replay_buckets'] for r in stats['rank_final']],
        preemptions=stats['kv_preemptions'])
    print({k:v for k,v in result.items() if k not in ('ids','traffic')},flush=True)
    (out/(mode+'.json')).write_text(json.dumps(result,indent=2))
    if mode=='load':
        assert not any(result['captures']) and not result['preemptions']
        if not (shared or legacy):
            assert result['shared']==[64]*4


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
