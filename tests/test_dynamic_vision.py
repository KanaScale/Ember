"""CPU-only dynamic geometry, prefix isolation, cancellation and true byte eviction."""
from io import BytesIO
from collections import OrderedDict
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ember.models.dynamic_vision import DynamicVision, image_shape
from ember.execution.text_protocol import TextConfig


def fake():
    obj = object.__new__(DynamicVision)
    obj.codec = SimpleNamespace(limit=512,encode=lambda s, _: [11]*len(s))
    obj.raw = dict(vision_start_token_id=1,vision_end_token_id=2,image_token_id=3)
    obj.settings = dict(size=dict(shortest_edge=65536,longest_edge=16777216),patch_size=16,merge_size=2)
    obj.cache, obj.weights, obj.cfg = OrderedDict(), {}, {}
    obj.hits = obj.bytes = obj.evictions = obj.misses = obj.weight_bytes = 0
    obj.device, obj.dtype, obj.limit = 'cpu',torch.float32, 64*4
    return obj


def sample(color, size):
    data = BytesIO()
    Image.new('RGB',size,color).save(data,format='PNG')
    return data.getvalue()


def test_visual_scope():
    v=fake()
    original=v.plan('A<image>B',[sample('blue',(32,32))],4)
    a,b=original.scoped('a'),original.scoped('b')
    assert a.ids==b.ids==original.ids
    assert a.spans==original.scoped('a').spans
    assert len({x.spans[0][1] for x in (a,b,original)})==3


def test_geometry_and_position_delta():
    v = fake()
    a,b = sample('red',(32,32)),sample('blue',(320,256))
    job = v.plan('A<image>B<image>C',[a,b],4)
    assert len(job.ids)==3+4+64+80
    assert job.positions[2] == (2,2,2) and job.positions[65]==(2,9,9)
    assert job.delta == (8-64)+(10-80)
    assert job.positions[-1][0]==len(job.ids)-1+job.delta
    assert v.plan('A<image>B<image>C',[b,a],4).namespace != job.namespace
    assert v.plan('A<image>B<image>C',[a,b],4).namespace == job.namespace
    with pytest.raises(ValueError):
        v.plan('<image>',[a,b],4)
    with pytest.raises(ValueError):
        v.plan('<image>',[a],500)
    with pytest.raises(ValueError):
        v.plan('<image>',[b'bad image'],4)
    with pytest.raises(ValueError):
        image_shape(1,500,32,v.settings['size'])
    with pytest.raises(ValueError):
        TextConfig('test','embed',vision_cache_mib=1)


def test_lru_retains_live_images(monkeypatch):
    from ember.models import dynamic_vision as impl
    v = fake()
    a, b = [sample(c,(32,32)) for c in ('red','blue')]
    monkeypatch.setattr(impl,'extract',lambda *args:torch.zeros(1))
    monkeypatch.setattr(impl,'encode',lambda *args:torch.full((64,1),float(v.misses)))
    job = v.plan('<image><image>',[a,a],1)
    v.bind(job, lambda:False)
    assert v.hits==v.misses==1 and job.spans[0][1] is job.spans[1][1]
    v.bind(v.plan('<image>',[b],1), lambda:True)
    assert v.misses==1
    v.bind(v.plan('<image>',[b],1), lambda:False)
    assert v.evictions==1 and v.bytes==v.limit and job.spans[0][1].sum()==64
    assert next(iter(v.cache.values())).sum()==128
