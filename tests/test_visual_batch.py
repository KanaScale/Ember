import torch
from tests.test_dynamic_vision import fake,sample
from ember.models import dynamic_vision as impl


def test_duplicate_grid_and_failure(monkeypatch):
    v=fake()
    v.limit=0
    a,b,bad=[sample(c,(32,32)) for c in ('red','blue','yellow')]
    inputs=[v.plan('<image>',[im],1) for im in (a,b,a,bad)]
    def unpack(raw,*args):
        if raw==bad:
            raise OSError()
        return torch.zeros(1)+(1 if raw==a else 2)
    monkeypatch.setattr(impl,'extract',unpack)
    monkeypatch.setattr(impl,'encode',lambda x,*args:x.reshape(2,1,1))
    failed=v.bind_many([(item,lambda:False) for item in inputs])
    assert list(failed)==[3] and v.widest==2 and v.calls==1 and v.shared==1
    assert inputs[0].spans[0][1] is inputs[2].spans[0][1]
    assert inputs[1].spans[0][1].item()==2


def test_batched_attention_isolation():
    torch.manual_seed(13)
    cfg=dict(hidden_size=8,num_heads=2,depth=1,spatial_merge_size=2,num_position_embeddings=4)
    weights={'pos_embed.weight':torch.randn(4,8)}
    for name in ('blocks.0.norm1','blocks.0.norm2','merger.norm'):
        weights[name+'.weight']=torch.ones(8)
        weights[name+'.bias']=torch.zeros(8)
    for name,i,o in [('patch_embed.proj',5,8),('blocks.0.attn.qkv',8,24),('blocks.0.attn.proj',8,8),
                     ('blocks.0.mlp.linear_fc1',8,16),('blocks.0.mlp.linear_fc2',16,8),
                     ('merger.linear_fc1',32,16),('merger.linear_fc2',16,8)]:
        weights[name+'.weight']=torch.randn(o,i)*.2
        weights[name+'.bias']=torch.randn(o)*.1
    x=torch.randn(3,8,5)
    actual=impl.encode(x,4,2,weights,cfg)
    expected=torch.stack([impl.encode(row,4,2,weights,cfg) for row in x])
    torch.testing.assert_close(actual,expected)
