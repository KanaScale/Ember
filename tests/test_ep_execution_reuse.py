from unittest.mock import Mock
import torch
import pytest
from ember.models.tp_fastpath import ResidualBackbone
from ember.models.dense import Backbone, DenseForCausalLM
from ember.models.qwen3_moe import Qwen3MoeConfig
from ember.models.dense_tp import build_tp_model

@pytest.mark.parametrize('small', [False, True])
def test_ep_bundle_prepares_both_phases_without_tp_vocab(monkeypatch, small):
    monkeypatch.setenv('EMBER_EP_SMALL_EXPERTS', '1' if small else '0')
    monkeypatch.setenv('EMBER_EP_EXECUTION_FUSION','1')
    c=Qwen3MoeConfig.from_dict(dict(model_type='qwen3_moe',vocab_size=32,
        hidden_size=2048,intermediate_size=768,num_hidden_layers=1,num_attention_heads=16,
        num_key_value_heads=2,head_dim=128,num_experts=128,num_experts_per_tok=8,
        moe_intermediate_size=768,norm_topk_prob=True))
    collective=Mock(world_size=4,rank=0)
    with torch.device('meta'):
        m=build_tp_model(c,collective,attention_tp_size=1,ep_fused_moe=True,ep_attention_dp=True)
    assert isinstance(m.model,ResidualBackbone)
    assert not hasattr(m.model.embed_tokens,'collective')
    a=m.model.layers[0].self_attn
    assert a.prefill_qkv_prepare is a.decode_qkv_prepare
    assert m.model.layers[0].mlp.attention_dp
    assert m.model.layers[0].mlp.small_decode == small
    assert m.ep_execution_contract['phases']==['prefill','decode']
    assert m.ep_execution_contract['version']==4
    assert a.prefill_qkv_prepare.keywords=={'exact_cute':True}

def test_shared_residual_backbone_dispatches_decode_only():
    c=Qwen3MoeConfig.from_dict(dict(model_type='qwen3_moe',vocab_size=32,
        hidden_size=8,intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=2,head_dim=4,num_experts=4,num_experts_per_tok=2,
        moe_intermediate_size=8,norm_topk_prob=True))
    model=ResidualBackbone(c)
    model.fused=False
    layer=model.layers[0]
    layer.self_attn.forward=Mock(side_effect=lambda x,*a:x*0.1)
    layer.self_attn.prefill=Mock(side_effect=lambda x,*a:x*0.1)
    layer.mlp.attention_dp=True
    layer.mlp.forward_decode=Mock(side_effect=lambda x:x*0.2)
    layer.mlp.forward=Mock(side_effect=lambda x:x*0.2)
    ids=torch.tensor([1])
    model(ids,None,None,None,None,None)
    assert layer.mlp.forward_decode.call_count==1
    model.prefill(ids,None,None)
    assert layer.mlp.forward_decode.call_count==1
    assert layer.mlp.forward.call_count==1
