import json
from types import SimpleNamespace

import pytest
import torch

from ember.cache.latent import LatentKVStore,LatentBatch
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import _model_identity
from ember.models.minicpm3 import MiniCPM3Config
from ember.models.dense_tp import allocate_dense_tp,load_dense_tp


def config():
    return dict(model_type='minicpm3',hidden_size=32,vocab_size=64,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=4,intermediate_size=64,q_lora_rank=12,
                kv_lora_rank=128,qk_nope_head_dim=8,qk_rope_head_dim=4,scale_emb=2.,
                scale_depth=1.4,dim_model_base=16,rms_norm_eps=1e-5,max_position_embeddings=512,
                rope_scaling=dict(type='longrope',short_factor=[1.,2.],long_factor=[1.,2.],
                                  original_max_position_embeddings=512))


def test_optional_assembly_identity(tmp_path):
    from ember.models.adapter import validate_model_execution
    raw = config()
    raw['qk_rope_head_dim'] = 32
    raw.pop('rope_scaling')
    (tmp_path/'config.json').write_text(json.dumps(raw))
    cfg = ParallelConfig(str(tmp_path),mla_fusion=True)
    record = _model_identity(cfg)
    assert record['configuration']['mla_fusion']
    assert 'mla_fusion' not in ParallelConfig(str(tmp_path)).compatibility()
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=record)))
    assert ParallelConfig(str(tmp_path),mode='load',archive=str(tmp_path)).mla_fusion
    with pytest.raises(ValueError,match='MLA fusion'):
        validate_model_execution(cfg,dict(model_type='qwen3'))


def test_partial_head_group():
    from unittest.mock import Mock
    from ember.cache.latent import LatentPrefill
    from dataclasses import replace
    layout = MiniCPM3Config.from_dict(config()).latent_layout(3,4,'float32')
    plan = LatentPrefill(replace(layout,heads=10),workspace=None)
    assert plan.layout.heads==16 and plan.extra==6
    plan.wrapper = Mock()
    plan.wrapper.run.side_effect = lambda query,kv_cache:query[0]
    q,r = torch.randn(5,10,128),torch.randn(5,10,64)
    out = plan.run(query=(q,r),kv_cache=None)
    torch.testing.assert_close(out,q)
    assert all(not t[:,10:].any() for t in plan.wrapper.run.call_args.kwargs['query'])


def test_mla_options(tmp_path):
    raw = config()
    (tmp_path/'config.json').write_text(json.dumps(raw))
    _model_identity(ParallelConfig(str(tmp_path),world_size=1,prefill_chunk_size=16))
    with pytest.raises(ValueError,match='chunked'):
        _model_identity(ParallelConfig(str(tmp_path),world_size=1,prefill_chunk_size=0))
    with pytest.raises(ValueError,match='static'):
        MiniCPM3Config.from_dict(dict(raw,rope_scaling=dict(raw['rope_scaling'],long_factor=[2.,3.])))


def expanded(model,tokens):
    import torch.nn.functional as F
    cfg = model.config
    x = model.model.embed_tokens(tokens)*cfg.scale_emb
    scale = cfg.scale_depth/cfg.num_hidden_layers**.5
    for layer in model.model.layers:
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_b_proj(a.q_a_layernorm(a.q_a_proj(h))).reshape(len(h),4,12)
        q,r = q.split([8,4],-1)
        c,kp = a.kv_a_proj_with_mqa(h).split([128,4],-1)
        k,v = a.kv_b_proj(a.kv_a_layernorm(c)).reshape(len(h),4,16).chunk(2,-1)
        angle = torch.outer(torch.arange(len(h)).float(),torch.tensor([1.,.005]))[:,None]
        def rotate(z):
            lo,hi = z.chunk(2,-1)
            return torch.cat([lo*angle.cos()-hi*angle.sin(),lo*angle.sin()+hi*angle.cos()],-1)
        query = torch.cat([q,rotate(r)],-1)
        keys = torch.cat([k,rotate(kp[:,None]).expand(-1,4,-1)],-1)
        y = F.scaled_dot_product_attention(query.transpose(0,1),keys.transpose(0,1),
                                           v.transpose(0,1),is_causal=True)
        x = x+a.o_proj(y.transpose(0,1).flatten(1))*scale
        x = x+layer.mlp(layer.post_attention_layernorm(x))*scale
    return model.lm_head(model.model.norm(x)/2)


@torch.inference_mode()
def test_mla_checkpoint_paging_and_tp(tmp_path):
    from safetensors.torch import save_file
    torch.manual_seed(41)
    cfg = MiniCPM3Config.from_dict(config())
    def args(n=1,i=0):
        return dict(collective=SimpleNamespace(rank=i,world_size=n),device='cpu',dtype=torch.float32)
    original = allocate_dense_tp(cfg,optimized=False,**args())
    for name,t in original.named_parameters():
        t.fill_(1.) if t.ndim==1 else t.normal_(std=.08)
    save_file(dict(original.named_parameters()),tmp_path/'model.safetensors')
    model = load_dense_tp(tmp_path,cfg,optimized=True,**args())
    p = cfg.latent_layout(9,4,'float32')
    cache = LatentKVStore(p,device='cpu')
    ids = torch.arange(9)
    ref = expanded(original,ids)
    slots = torch.tensor([20,21,22,23,4,5,6,7,12])
    torch.testing.assert_close(model.prefill(ids,slots,cache),ref[-1])
    assert not cache.rope[:,:,4:].any()
    cache.zero()
    model.prefill_chunk(ids[:4],slots[:4],slots[:0],cache,sample=False)
    chunk = model.prefill_chunk(ids[4:8],slots[4:8],slots[:4],cache,sample=True)
    torch.testing.assert_close(chunk,ref[7])
    out = model(ids[-1:],ids[-1:],slots[-1:],slots[None],torch.tensor([9]),cache)
    torch.testing.assert_close(out,ref[-1:])
    batch = LatentBatch(p)
    batch.plan([SimpleNamespace(start=4,token_ids=(1,2,3,4))],[(5,1)])
    out = model.prefill_batch(ids[4:8],ids[4:8],slots[4:8],cache,batch,torch.arange(4))
    torch.testing.assert_close(out,ref[4:8])
    shards = [load_dense_tp(tmp_path,cfg,optimized=True,**args(2,i)).model.layers[0].self_attn
              for i in range(2)]
    for name in ('q_b_proj','kv_b_proj','o_proj'):
        actual = torch.cat([getattr(m,name).weight for m in shards],1 if name=='o_proj' else 0)
        torch.testing.assert_close(actual,getattr(original.model.layers[0].self_attn,name).weight)
    for m in shards:
        torch.testing.assert_close(m.kv_a_proj_with_mqa.weight,original.model.layers[0].self_attn.kv_a_proj_with_mqa.weight)
