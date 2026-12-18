"""Idle same-prefix layer probe. Compare logical routes before storage rounding."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import sys
import time


@contextmanager
def trace(model, collective, folder):
    import torch
    from ember.models import int8_expert_kernel as kernels
    hooks=[]
    snapshots={}
    output={}
    original=kernels.routed
    def save(name,x):
        if name not in snapshots:
            snapshots[name]=x.detach().clone()
    def routed(x,ids,scores,bank,start,**options):
        if 'routes' not in snapshots:
            save('ids',ids)
            save('scores',scores)
            save('routes',original(x,ids,scores,bank,start,unreduced=True))
        return original(x,ids,scores,bank,start,**options)
    def attach(layer,index):
        hooks.append(layer.self_attn.qkv_proj.register_forward_pre_hook(
            lambda _,args:save(f'{index}.norm',args[0])))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(
            lambda _,args,y:save(f'{index}.attention',y)))
        hooks.append(layer.mlp.gate.register_forward_pre_hook(
            lambda _,args:save(f'{index}.mlp_in',args[0])))
        hooks.append(layer.mlp.register_forward_hook(
            lambda _,args,y:save(f'{index}.mlp_out',y)))
    try:
        for i,layer in enumerate(model.model.layers):
            attach(layer,i)
        previous=model.model
        if Path(folder).name=='residual':
            from ember.models.tp_fastpath import ResidualBackbone
            from copy import copy
            model.model=copy(previous)
            model.model.__class__=ResidualBackbone
            model.model.residual_in_fp32=model.config.residual_in_fp32
            model.model.fused=True
        kernels.routed=routed
        yield output
    finally:
        model.model=previous
        kernels.routed=original
        for h in hooks:
            h.remove()
    torch.save({k:t.cpu() for k,t in snapshots.items()},Path(folder)/f'{collective.rank}.pt')
    output['layers']=len(model.model.layers)


def compare(left,right):
    import torch
    def read(p,n):
        ranks=[torch.load(p/f'{r}.pt',weights_only=True) for r in range(n)]
        d=ranks[0]
        d['routes']=sum(r['routes'] for r in ranks)
        d['replicated']=all(torch.equal(r['0.mlp_out'],d['0.mlp_out']) for r in ranks)
        return d
    a,b=read(left,2),read(right,4)
    def diff(x,y):
        return [int((x!=y).sum()),float((x.float()-y.float()).abs().max())]
    names=['0.norm','0.attention','0.mlp_in','ids','scores','routes','0.mlp_out','1.norm']
    result={k:diff(a[k],b[k]) for k in names}
    result['ranks_agree']=[a['replicated'],b['replicated']]
    for width,d in [(2,a),(4,b)]:
        parts=[torch.where((d['ids']//(128//width)==r).unsqueeze(-1),d['routes'],0.).sum(1).bfloat16()
               for r in range(width)]
        simulated=torch.stack(parts).float().sum(0).bfloat16()
        result['reconstruction'+str(width)]=diff(simulated,d['0.mlp_out'])
    result['layers_equal']=sum(torch.equal(a[f'{i}.mlp_out'],b[f'{i}.mlp_out']) for i in range(48))
    return result


def main(out,mode,started):
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    from experiments.extension_quality import benchmark
    root=out.parent.parent/'extensions-20261218'
    width=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    fixture=Path(os.environ.get('EMBER_HYBRID_RUN',out))
    owner=out.name.startswith('owner')
    config=ParallelConfig(str(root/'moe-int8'),world_size=width,attention_tp_size=2 if width>2 else 0,
        mode=mode,archive=str(fixture/'archive'),ep_attention_dp=owner,ep_decode_relay=owner,
        max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=width==2,optimized=True,overlap_weight_loading=True)
    engine=DistributedEngine(config,log_dir=out/(mode+'-worker'))
    try:
        rec=dict(ready=time.monotonic()-started)
        (out/(mode+'.ready')).touch()
        engine.tokenizer.eos_token_id=None
        old=json.loads((root/'p50plain/load.json').read_text())['ids']
        ids=engine.tokenizer.encode('What is 2+2?',add_special_tokens=True)+old[1][:5]
        rec['probe']=engine.generate('The capital of France is',8)['token_ids']
        assert rec['probe']==old[0][:8]
        if mode=='load' and out.name.startswith('trace'):
            engine._diagnostic('teacher',tokens=ids[:1],precision_trace=str(out))
            if width>2:
                sub=out/'residual'
                sub.mkdir()
                engine._diagnostic('teacher',tokens=ids[:1],precision_trace=str(sub))
                for path in [out,sub]:
                    res=compare(out.parent/'trace2',path)
                    (path/'proof.json').write_text(json.dumps(res))
                    print(path.name,res,flush=True)
            return
        if mode=='load':
            rec.update(benchmark(engine,reset=True))
            rec['matches']=[sum(i==j for i,j in zip(x,y,strict=True)) for x,y in zip(old,rec['ids'],strict=True)]
            reports=engine.teacher_logits(ids)
            values=reports[0]['logits']
            assert all(r['logits']==values for r in reports)
            rec['scores']=[values[18],values[17]]
            rec['top']=max(range(len(values)),key=values.__getitem__)
            if not owner:
                engine._diagnostic('teacher',tokens=ids[:1],precision_trace=str(out))
                if width>2:
                    rec['trace']=compare(out.parent/'trace2',out)
            if width>2:
                rec['buckets']=engine.validate_graphs()
    finally:
        engine.close()
    stats=engine.execution_stats()
    rec.update(captures=[r['cuda_capture_calls'] for r in stats['rank_final']],preemptions=stats['kv_preemptions'])
    print({k:v for k,v in rec.items() if k not in ('ids','buckets')},flush=True)
    (out/(mode+'.json')).write_text(json.dumps(rec,indent=2))
    if mode=='load':
        assert not any(rec['captures']) and not rec['preemptions']
        if out.name!='ep4':
            assert rec['matches']==[64]*4 and rec['scores']==[27.125,27.0]
            if 'trace' in rec:
                assert rec['trace']['layers_equal']==48


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
