from types import SimpleNamespace
import pytest
import torch
from ember.models.int8_experts import Int8Experts
from ember.models.qwen3_moe import Qwen3MoeConfig
from ember.weights.quantize_experts import quantize
from ember.weights.expert_slices import ExpertSlices


def test_nonlocal_experts_and_weights():
    cfg = SimpleNamespace(num_experts=4,num_experts_per_tok=2,hidden_size=8,moe_intermediate_size=6,
                          norm_topk_prob=True)
    torch.manual_seed(1)
    x = torch.randn(4,8)
    weights = torch.randn(4,8)
    gu,down = quantize(torch.randn(4*12,8)),quantize(torch.randn(4*8,6))
    def run(n,r,slots=None):
        c = SimpleNamespace(world_size=n,rank=r,all_reduce=lambda x:x)
        layer = Int8Experts(cfg,c)
        if slots is not None:
            layer.experts.register_buffer('placement',torch.tensor(slots,dtype=torch.int32))
        layer.gate.weight.data.copy_(weights)
        local = slice(r*(4//n),(r+1)*(4//n))
        for name,(q,scale) in [('gate_up_proj',gu),('down_proj',down)]:
            for suffix,t in [('',q),('_scale',scale)]:
                target = getattr(layer.experts,name+suffix)
                value = t.view(4,*target.shape[1:])
                if slots is not None:
                    value = value[torch.tensor(slots).argsort()]
                target.data.copy_(value[local])
        return layer(x)
    full = run(1,0)
    assert full.abs().max()>0
    slots = (3,0,2,1)
    torch.testing.assert_close(full,run(2,0,slots)+run(2,1,slots))
    torch.testing.assert_close(full,run(2,0)+run(2,1))
    assert len(list(ExpertSlices.keys('a.experts.gate_up_proj_scale',4)))==8


def test_zero_row():
    q,s = quantize(torch.zeros(1,16))
    assert (q==128).all() and s.item()>0


def test_reject_unknown_layout():
    with pytest.raises(ValueError,match='unsupported expert layout'):
        Qwen3MoeConfig.from_dict(dict(model_type='qwen3_moe',num_experts=4,num_experts_per_tok=2,
            hidden_size=8,num_attention_heads=2,num_key_value_heads=1,num_hidden_layers=1,vocab_size=100,
            intermediate_size=8,moe_intermediate_size=4,ember_experts={}))
