import torch
from ember.execution.expert_traffic import destinations,pack,restore


def test_coalesce_and_round_trip():
    ids=torch.tensor([[0,1,2],[0,3,4],[5,6,7]])
    hit,remote=destinations(ids,8,2)
    assert hit.tolist()==[[True,False],[True,True],[False,True]]
    assert not remote.any()
    _,remote=destinations(ids,8,2,torch.tensor([0,0,0]))
    assert remote.tolist()==[[False,False],[False,True],[False,True]]
    v=torch.randn(3,4,dtype=torch.bfloat16)
    for mask in (*hit.T,torch.zeros(3,dtype=torch.bool)):
        idx=mask.nonzero().flatten()
        assert torch.equal(restore(pack(v,idx),idx,v.shape),v*mask[:,None])
