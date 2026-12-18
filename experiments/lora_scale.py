"""P16 full-depth controlled LoRA fixture, SAVE and separate LOAD processes."""
from pathlib import Path
import sys

from experiments.feature_validation import PREV
from experiments.startup_fairness import RUNS, clock, read, write

ROOT = RUNS/'service-20261217'
ADAPTERS = {key:ROOT/('p16-'+key) for key in ('left','right')}


def prepare():
    import torch
    from safetensors.torch import save_file
    from ember.weights.lora import prepare as convert
    model = Path(read(PREV/'config.json')['model'])
    cfg = read(model/'config.json')
    rank = 16
    generator = torch.Generator().manual_seed(1616)
    for name,folder in ADAPTERS.items():
        raw = ROOT/('p16-peft-'+name)
        raw.mkdir()
        write(raw/'adapter_config.json',dict(peft_type='LORA',r=rank,lora_alpha=rank,bias='none'))
        tensors = {}
        for layer in range(cfg['num_hidden_layers']):
            q = cfg['num_attention_heads']*cfg['head_dim']
            kv = cfg['num_key_value_heads']*cfg['head_dim']
            hidden = cfg['hidden_size']
            for kind,d,n in (('q',hidden,q),('v',hidden,kv),('o',q,hidden)):
                key = f'base_model.model.model.layers.{layer}.self_attn.{kind}_proj'
                tensors[key+'.lora_A.weight'] = torch.randn(rank,d,generator=generator)*0.002
                tensors[key+'.lora_B.weight'] = torch.randn(n,rank,generator=generator)*0.015
        save_file(tensors,raw/'adapter_model.safetensors')
        print(name,convert(model,raw,folder),flush=True)


def main(folder, version):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    saving = cfg.mode=='save'
    engine = DistributedEngine(cfg,lora_adapters=None if saving else ADAPTERS)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id = None
        layout = cfg.lora_graph
        assert layout['version']==5 and layout['rank']==16 and len(layout['targets'])==192
        if saving:
            ids = engine.generate(read(folder/'prompts.json')[0],32)['token_ids']
            write(folder/'save.json',dict(tokens=ids,layout=layout))
            assert ids==read(PREV/'events.json')[0]['token_ids']
        else:
            verify(engine,folder,version)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


def verify(engine,folder,version):
    from queue import SimpleQueue
    control = version.endswith('control')
    save = read(ROOT/('native-'+version[:4]+'-save')/'engine.json')
    for now,prior in zip(engine.rank_startup,save['rank_startup'],strict=True):
        assert now['stages']['lora_graph']==prior['stages']['lora_graph']
        assert 'ember.weights.lora_kernel' not in now['stages']['imports']['ready']['loaded']
    slots = engine._adapter_slots
    if control:
        engine._adapter_slots = None
    prompt = read(folder/'prompts.json')[0]
    aliases = (None,None,'left','left','left','right','right','right')

    def prime():
        engine.trim_kv_cache()
        for key in (None,*ADAPTERS):
            engine.generate(prompt,1,adapter=key)

    def batch(keys,count):
        ticks = []
        class Sink:
            def put(self, ids):
                ticks.append(clock())
        futures = engine.submit_many([prompt]*len(keys),count,adapter=keys,stream_sinks=[Sink() for _ in keys])
        rows = [f.result(150)['token_ids'] for f in futures]
        assert len(ticks)==count*len(keys) and all(len(row)==count for row in rows)
        if count==256:
            begin,end = ticks[64*8-1],ticks[192*8-1]
            return dict(rows=rows,begin=begin,end=end,concurrency=8,tokens=1024,tps=1024e9/(end-begin))
        return rows

    start = clock()
    cold = batch(aliases[::-1],16)
    first = (clock()-start)/1e9
    prime()
    warm = batch(aliases,16)
    prime()
    active = batch(aliases,256)
    print('active',active['tps'],flush=True)
    assert len({tuple(row) for row in active['rows']})==3
    prime()
    base = batch([None]*8,256)
    assert base['rows']==read(ROOT/'native-p14f-service/service.json')['result']['lora']['base']['rows']
    assert active['rows'][:2]==base['rows'][:2]
    prime()
    pad = batch(('left','left',None,'right','right'),16)
    prime()
    isolated = batch(('left',None,'right','left','right'),16)
    result = dict(cold=cold,warm=warm,pad=pad,isolated=isolated,active=active,base=base,control=control,cold16=first)
    write(folder/'batches.json',result)
    if not control:
        ref = read(ROOT/('native-'+version+'control-service')/'batches.json')
        for key in ('cold','warm','pad','isolated','active'):
            a,b = result[key],ref[key]
            if key=='active':
                a,b = a['rows'],b['rows']
            print(key,'differences',[(i,next(j for j,t in enumerate(zip(x,y)) if t[0]!=t[1]))
                                      for i,(x,y) in enumerate(zip(a,b)) if x!=y],flush=True)
            assert a==b
    engine._adapter_slots = slots
    # Exercise a live request while loading another slot, then reuse the alias.
    engine.trim_kv_cache()
    right = engine.generate(prompt,32,adapter='right')['token_ids']
    left = engine.generate(prompt,32,adapter='left')['token_ids']
    assert left!=right
    pipe = SimpleQueue()
    a = engine.submit_generation(prompt,96,adapter='left',sink=pipe)
    pipe.get(timeout=30)
    def rejected(fn,*args,**kwargs):
        try:
            fn(*args,**kwargs)
        except ValueError as e:
            return str(e)
        raise AssertionError('expected operation to be rejected')
    assert 'in use' in rejected(engine.unload_adapter,'left')
    start = clock()
    assert engine.unload_adapter('right')['slot']==2
    assert 'unknown' in rejected(engine.submit_generation,prompt,1,adapter='right')
    bound = engine.load_adapter('right',ADAPTERS['left'])
    update_seconds = (clock()-start)/1e9
    assert bound['slot']==2 and bound['digest']==engine._adapters['left']['digest']
    assert 'no free' in rejected(engine.load_adapter,'extra',ADAPTERS['left'])
    survivor = a.result(60)['token_ids']
    assert engine.generate(prompt,32,adapter='right')['token_ids']==left
    engine.unload_adapter('left')
    engine.unload_adapter('right')
    assert not engine._adapters
    assert engine.load_adapter('right',ADAPTERS['right'])['slot']==1
    engine.trim_kv_cache()
    assert engine.generate(prompt,32,adapter='right')['token_ids']==right
    assert not engine.scheduler.has_work and not engine.scheduler.preemptions
    assert not (engine._sampling or engine._futures or engine._pending_decode)
    write(folder/'service.json',dict(verified=True,update_seconds=update_seconds,
          survivor=survivor,left=left,right=right,slots=engine._adapter_slots,**result))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        main(Path(sys.argv[1]),sys.argv[2])
