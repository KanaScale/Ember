import json
import pytest
from ember.execution.expert_placement import plan, prepare, validate


def test_ordered_rounding():
    import torch
    from ember.models.int8_experts import ordered_sum
    ids = torch.tensor([[0,3,4,6],[5,2,1,7]])
    values = torch.randn(2,4,32,generator=torch.Generator().manual_seed(712))
    def parts(group):
        return [torch.where((group==r).unsqueeze(-1),values,0.) for r in range(2)]
    expected = sum(x.sum(1).bfloat16() for x in parts(ids//4))
    moved = parts(ids%2)
    assert not torch.equal(expected,sum(x.sum(1).bfloat16() for x in moved))
    assert torch.equal(ordered_sum(sum(moved),ids,4,2,torch.bfloat16),expected)


def test_balanced_and_skewed(tmp_path):
    assert plan([0]*4,2)==tuple(range(4))
    assert plan([1]*4,2)==tuple(range(4))
    for width in (2,4):
        scores = [23,22,20,19,5,4,3,1]
        slots = plan(scores,width)
        assert sorted(slots)==list(range(8))
        loads = [sum(c for i,c in enumerate(scores) if slots[i]//(8//width)==r) for r in range(width)]
        assert max(loads)<sum(scores[:8//width])
    path = tmp_path/'sample.json'
    model = dict(ember_experts={'format':'int8'},num_experts=8,num_hidden_layers=1)
    path.write_text(json.dumps(dict(model=model,counts=[scores])))
    assert prepare(path,model,4)==validate([slots],model)
    with pytest.raises(ValueError):
        prepare(path,dict(model,num_experts=4),2)
    with pytest.raises(ValueError):
        validate([[0]*8],model)
    with pytest.raises(ValueError):
        plan([-3,3],2)
