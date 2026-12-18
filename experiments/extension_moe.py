"""One full Qwen3 MoE TP1 archive and a direct real routed expert kernel check."""
import json
from pathlib import Path
import os
import sys
import time


def numeric(root):
    import torch
    from safetensors import safe_open
    from types import SimpleNamespace
    from ember.models.int8_expert_kernel import routed
    from ember.models.int8_experts import reference
    index = json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
    def get(name):
        k='model.layers.0.'+name+'.weight'
        with safe_open(root/index[k],framework='pt') as f:
            return f.get_tensor(k)
    # Real first-layer normalized embeddings, actual top-8 routing.
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(str(root/'tokenizer.json')).encode('The capital of France is').ids
    with safe_open(root/index['model.embed_tokens.weight'],framework='pt') as f:
        x = torch.stack([f.get_slice('model.embed_tokens.weight')[i] for i in ids])
    x = torch.nn.functional.rms_norm(x.float(),(2048,),get('input_layernorm').float(),1e-6).bfloat16()
    scores, selected = (x@get('mlp.gate').T).float().softmax(-1).topk(8)
    scores = scores/scores.sum(-1,keepdim=True)
    keys, remap = torch.unique(selected,return_inverse=True)
    bank = {}
    for key in ('gate_up_proj','down_proj'):
        for part,kind in [('', 'weight'),('_scale','scale')]:
            def read(i,w):
                k=f'model.layers.0.mlp.experts.{i}.{w}_proj.{kind}'
                with safe_open(root/index[k],framework='pt') as f:
                    return f.get_tensor(k)
            parts = ['down'] if key=='down_proj' else ['gate','up']
            bank[key+part] = torch.stack([torch.cat([read(i,w) for w in parts]) for i in keys.tolist()])
    expected = reference(x,remap,scores,SimpleNamespace(**bank),0)
    cuda = SimpleNamespace(**{k:w.cuda() for k,w in bank.items()})
    a,b,c = x.cuda(),remap.cuda(),scores.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    actual = routed(a,b,c,cuda,0).cpu()
    diff = (actual.float()-expected.float()).abs()
    rel = float(diff.norm()/expected.float().norm())
    assert rel < .02,rel
    return dict(selected=selected.tolist(),active=len(keys),rel=rel,max_abs=diff.max().item(),
                peak_intermediate=torch.cuda.max_memory_allocated()-base)


def main(out, mode, started):
    root = out.parent/'moe-int8'
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    cfg = ParallelConfig(model=str(root),world_size=1,mode=mode,archive=str(out/'archive'),
        max_batch=4,max_context=128,num_blocks=40,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=True,optimized=True,overlap_weight_loading=True)
    engine = DistributedEngine(cfg,log_dir=out/(mode+'-worker'))
    try:
        ready = time.monotonic()-started
        (out/(mode+'.ready')).touch()
        print('ready',ready,flush=True)
        checks = engine.validate_graphs()
        prompt = 'The capital of France is'
        first = engine.generate(prompt,8)
        print(first,flush=True)
        prompts = [prompt,'What is 2+2?','Count to ten:', 'Hello, my name is']
        engine.tokenizer.eos_token_id = None
        control = engine.generate_many(prompts,32)
        ids = [r['token_ids'] for r in control]
        if mode=='load':
            saved = json.loads((out/'save.json').read_bytes())
            assert saved['ids']==ids and saved['first']['token_ids']==first['token_ids']
        begin = time.monotonic()
        for _ in range(4):
            assert [r['token_ids'] for r in engine.generate_many(prompts,32)]==ids
        seconds = time.monotonic()-begin
    finally:
        engine.close()
    stats=engine.execution_stats()
    rec=dict(first=first,ids=ids,seconds=seconds,tps=sum(map(len,ids))*4/seconds,ready=ready,
             checks=checks,captures=stats['rank_final'][0]['cuda_capture_calls'],preemptions=stats['kv_preemptions'])
    if mode=='load':
        assert rec['captures']==0
        rec['numeric']=numeric(root)
    (out/(mode+'.json')).write_text(json.dumps(rec,indent=2))
    print(ready,rec['tps'],rec.get('numeric'))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
