"""Real MiniCPM3 weights. Compare the absorbed TP forward with separate, expanded FP32 K and V."""
import os
from pathlib import Path

from experiments.startup_fairness import ROOT, RUNS, clock, read, write

MODEL = Path('/data/nvme2/kanascale/models/MiniCPM3-4B')
BASE = RUNS/'mla-20261217'


def configure(folder,cfg,env,version,action):
    from tokenizers import Tokenizer
    cfg.clear()
    cfg.update(model=str(MODEL),world_size=4,max_batch=64,max_context=8192,block_size=16,
               num_blocks=12289,optimized=True,weight_packing=True,overlap_weight_loading=True,
               decode_fastpath=True,pack_tp_buffers=True,attention='flashinfer',dtype='bfloat16',
               prefill_chunk_size=512,prefill_token_relay=True,admission_window_ms=4,
               mode='save' if action=='save' else 'load',archive=str(BASE/('archive-'+version)))
    if version.startswith('p29'):
        cfg.update(elastic_kv=True,device_memory_budget_mib=12000)
    if version.startswith(('p33','p34','p35')):
        # Two same-node TP2 engines. Packed multicast communication applies to TP4 only.
        cfg.update(world_size=2,pack_tp_buffers=False,elastic_kv=True,device_memory_budget_mib=16384,
                   kv_budget_mib=7800,archive=str(BASE/'archive-p33a'))
    elif version.startswith(('p30','p31','p32')):
        assert action!='save'
        cfg.update(elastic_kv=True,device_memory_budget_mib=12000,kv_budget_mib=7800,
                   archive=str(BASE/'archive-p29b'))
    if version.startswith('p28fixed'):
        cfg['archive'] = str(BASE/'archive-p28c')
    if action!='save' and version in ('p27reverse','p28plain','p25compat'):
        source = dict(p27reverse='p27a',p28plain='p28c',p25compat='p25a')[version]
        cfg['archive'] = str(BASE/('archive-'+source))
    for key in ('EMBER_EXECUTION_IMAGE','EMBER_NATIVE_LOAD','EMBER_RESIDENT_WEIGHTS','EMBER_IMAGE_STARTUP',
                'EMBER_WEIGHT_RESTORE','EMBER_PREFILL_AOT','EMBER_FLASHINFER_AOT','EMBER_PREFILL_INIT_PLAN',
                'EMBER_EXACT_CUTE_NORM','EMBER_DECODE_LIVE_KV','EMBER_SAVED_PREFILL_PLANS'):
        env.pop(key,None)
    if action=='save':
        if version.startswith(('p24','p25','p26','p27','p28','p29','p33')):
            cfg['mla_fusion'] = True
        env['EMBER_WEIGHT_INDEX']='1'
        for key in ('EMBER_WEIGHT_TRANSFER_LIBRARY','EMBER_WEIGHT_TRANSFER_OVERLAP','EMBER_EARLY_MODEL_META',
                    'EMBER_WEIGHT_ON_STORAGE','EMBER_WEIGHT_TRANSFER_PLAN'):
            env.pop(key,None)
    if version=='p28plain':
        for key in ('EMBER_WEIGHT_TRANSFER_LIBRARY','EMBER_WEIGHT_TRANSFER_OVERLAP',
                    'EMBER_WEIGHT_ON_STORAGE','EMBER_WEIGHT_TRANSFER_PLAN','EMBER_EARLY_MODEL_META'):
            env.pop(key,None)
    t = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    prompts = [chat('中国的首都是哪里？直接回答城市名称。')]*5
    for i in range(128):
        s = f'Example {i}. '+'A page table maps logical tokens to physical KV pages. '*300
        ids = t.encode(s,add_special_tokens=False).ids[:2047]
        text = t.decode(ids)
        assert len(t.encode(text,add_special_tokens=False).ids)==2047
        prompts.append(text)
    write(folder/'prompts.json',prompts)


def chat(text):
    return '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'


def expanded(tokens):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    raw = read(MODEL/'config.json')
    w = load_file(MODEL/'model.safetensors',device='cpu')
    device = 'cuda'
    n = len(tokens)
    def get(name):
        return w[name+'.weight'].to(device=device,dtype=torch.float32)
    h = raw['num_attention_heads']
    rot = raw['qk_rope_head_dim']
    scale = raw['scale_depth']/raw['num_hidden_layers']**.5
    angle = torch.outer(torch.arange(n,device=device).float(),
        (10000.**(-torch.arange(0,rot,2,device=device)/rot))/
        torch.tensor(raw['rope_scaling']['short_factor'],device=device))[:,None]
    def rotate(z):
        a,b = z.chunk(2,-1)
        return torch.cat((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
    def norm(x,k,eps=1e-5):
        return F.rms_norm(x,(x.shape[-1],),get(k),eps=eps)
    embedding = get('model.embed_tokens')
    x = embedding[tokens]*raw['scale_emb']
    for i in range(raw['num_hidden_layers']):
        layer = f'model.layers.{i}.'
        a = layer+'self_attn.'
        z = norm(x,layer+'input_layernorm')
        q = F.linear(norm(F.linear(z,get(a+'q_a_proj')),a+'q_a_layernorm',1e-6),get(a+'q_b_proj'))
        q,r = q.reshape(n,h,-1).split([64,32],-1)
        c,s = F.linear(z,get(a+'kv_a_proj_with_mqa')).split([256,32],-1)
        kv = F.linear(norm(c,a+'kv_a_layernorm',1e-6),get(a+'kv_b_proj'))
        k,v = kv.view(n,h,-1).chunk(2,-1)
        query = torch.cat((q,rotate(r)),2).transpose(0,1)
        keys = torch.cat((k,rotate(s[:,None]).expand(-1,h,-1)),2).transpose(0,1)
        y = F.scaled_dot_product_attention(query,keys,v.transpose(0,1),is_causal=True)
        x = x+F.linear(y.transpose(0,1).flatten(1),get(a+'o_proj'))*scale
        z = norm(x,layer+'post_attention_layernorm')
        m = layer+'mlp.'
        z = F.silu(F.linear(z,get(m+'gate_proj')))*F.linear(z,get(m+'up_proj'))
        x = x+F.linear(z,get(m+'down_proj'))*scale
    return F.linear(norm(x[-1],'model.norm')/(raw['hidden_size']/raw['dim_model_base']),embedding)


def boundary():
    import torch
    from ember.cache.latent import LatentLayout,LatentPrefill
    p = LatentLayout(1,96,16,10,256,32,64,64,rope_storage=64)
    plan = LatentPrefill(p,workspace=torch.empty(128<<20,dtype=torch.uint8,device='cuda'))
    plan.plan(past_slots=range(820),write_slots=range(820,1332),blocks=range(1,85))
    torch.manual_seed(23)
    def sample(*shape):
        return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
    c,k = sample(96,16,256),sample(96,16,64)
    q,r = sample(512,10,256),sample(512,10,64)
    # Make key 832 dominate row 12 so an omitted or future key is observable.
    c.flatten(0,1)[16+832].fill_(4.)
    q[12].fill_(1.)
    out = plan.run(query=(q,r),kv_cache=(c,k))
    ck,kr = [x.flatten(0,1)[16:16+1332].float() for x in (c,k)]
    dots = q[11:14].float()@ck.T+r[11:14].float()@kr.T
    mask = torch.arange(1332,device='cuda')>torch.arange(831,834,device='cuda')[:,None,None]
    ref = (dots*p.scale).masked_fill(mask,-torch.inf).softmax(-1)@ck
    err = ((out[11:14].float()-ref).norm(dim=(1,2))/ref.norm(dim=(1,2))).tolist()
    assert max(err)<.02,err
    return err


def check_prepare():
    from types import SimpleNamespace
    import torch
    from ember.models.mla_prepare import prepare
    torch.manual_seed(24)
    def sample(*shape):
        return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    q = sample(7,10,96)[:,:,64:]
    c = sample(7,256)
    k = sample(7,288)[:,256:]
    angle = torch.randn(7,16,device='cuda').repeat(1,2)
    co,si = angle.cos(),angle.sin()
    slots = torch.tensor([27,28,29,30,31,16,17],device='cuda')
    cache = SimpleNamespace(rope=sample(1,32,64),latent=sample(1,32,256))
    def reference(x):
        left,right = x.float().chunk(2,-1)
        return torch.nn.functional.pad((x.float()*co[:,None]+
            torch.cat((-right,left),-1)*si[:,None]).bfloat16(),(0,32))
    qr,kr = reference(q),reference(k[:,None])[:,0]
    rope,latent = cache.rope.clone(),cache.latent.clone()
    rope[0,slots],latent[0,slots] = kr,c
    out = prepare(q,k,c,(co,si),slots,cache,0)
    assert torch.equal(qr,out) and torch.equal(cache.rope,rope) and torch.equal(cache.latent,latent)
    return dict(rotary=True,latent=True,untouched=True)


def probe(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    engine = DistributedEngine(cfg,log_dir=folder/'workers')
    try:
        write(folder/'marks.json',dict(ready=clock()))
        checks = engine.validate_graphs()
        write(folder/'checks.json',checks)
        assert len(checks)==4 and all(len(r['graphs'])==10 for r in checks)
        t = engine.tokenizer
        prompts = read(folder/'prompts.json')
        assert all(len(t.encode(p))==2048 for p in prompts[5:])
        tokens = t.encode(chat('请记住以下信息。'+'这是无关的信息。'*6+'中国的首都是哪里？只回答城市名。'))
        reports = engine.teacher_logits(tokens,prefill_chunk_size=17)
        assert all(r['logits']==reports[0]['logits'] for r in reports)
        values = reports[0]['logits']
        cases = []
        filler = '这里是用于测试的无关记录。'
        width = len(t.encode(filler*20,add_special_tokens=False))/20
        for target,code,position in ((0,'5719',0),(3072,'3842',.2),(7168,'8571',.75)):
            count = int(target/width)
            lines = [filler]*count
            lines.insert(int(count*position),'唯一的通行码为'+code+'。')
            prompt = chat(''.join(lines)+'\n请只回答上文中的四位通行码。')
            length = len(t.encode(prompt))
            assert length+12<=cfg.max_context
            response = engine.generate(prompt,12)
            cases.append(dict(length=length,position=position,code=code,answer=response['text'],
                              ids=response['token_ids'],correct=code in response['text']))
            write(folder/'retrieval.json',cases)
        end_token = t.eos_token_id
        t.eos_token_id = None
        first = engine.generate(prompts[0],32)
        write(folder/'first.json',first)
        if cfg.elastic_kv:
            before = engine.kv_memory()
            if cfg.kv_budget_mib:
                ceiling = engine.memory_budget.copy()
                group = engine.rank_startup[0]['kv_residency']['group_bytes']
                trimmed = engine.set_kv_budget_mib(group//2**20)
                assert engine.memory_budget['kv_group_limit']==1
                # A long prompt fits one group. Two prompts in succession
                # must evict old prefixes without opening a second group.
                t.eos_token_id = end_token
                assert engine.generate(prompt,12)['token_ids']==cases[-1]['ids']
                engine.generate(prompts[5],12)
                shrunk = engine.kv_memory()
                assert all(v['kv_residency']['mapped_groups']==[0] for v in shrunk)
                grown = engine.set_kv_budget_mib()
                assert engine.memory_budget==ceiling
                assert all(v['kv_residency']['mapped_groups']==[0] for v in grown)
                write(folder/'resize.json',dict(ceiling=ceiling,shrunk=shrunk,grown=grown))
            else:
                trimmed = engine.trim_kv_cache()
            t.eos_token_id = end_token
            # Keep a prefix so the long retrieval crosses into remapped pages.
            engine.generate(prompts[5],12)
            replay = engine.generate(prompt,12)['token_ids']
            assert replay==cases[-1]['ids'],(replay,cases[-1]['ids'])
            restored = engine.kv_memory()
            for a,b,c in zip(before,trimmed,restored,strict=True):
                assert a['kv_residency']['resident_bytes']>b['kv_residency']['resident_bytes']
                assert b['kv_residency']['mapped_groups']==[0]
                assert c['kv_residency']['commits']>b['kv_residency']['commits']
            write(folder/'mapping.json',dict(before=before,trimmed=trimmed,restored=restored,
                                              replay_ids=replay))
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    if cfg.mla_fusion:
        write(folder/'fused.json',check_prepare())
    write(folder/'boundary.json',boundary())
    ref = expanded(tokens)
    actual = torch.tensor(values,device=ref.device)
    result = dict(tokens=len(tokens),top1=actual.argmax().item(),reference=ref.argmax().item(),
                  relative=((actual-ref).norm()/ref.norm()).item(),
                  cosine=torch.nn.functional.cosine_similarity(actual,ref,dim=0).item())
    write(folder/'numeric.json',result)
    assert result['cosine']>.99 and result['top1']==result['reference'],result


if __name__=='__main__':
    import sys
    probe(Path(sys.argv[1]))
