from types import SimpleNamespace
import pytest
from ember.execution.text_protocol import TextConfig
from ember.distributed.visual_group import GroupVision


def test_visual_archive_and_lease():
    config=TextConfig('x','hybrid',tp_size=2,vision_cache_mib=0)
    saved=dict(task='hybrid',batch=4,context=256,dtype='bfloat16',hybrid_tp=dict(width=2))
    with pytest.raises(ValueError):
        config.check_archive(saved)
    saved['hybrid_tp']['visual_rows']=128
    config.check_archive(saved)
    v=GroupVision.__new__(GroupVision)
    calls=[]
    def call(op,data,*,peers=None):
        if op=="images":
            assert peers[0][2].spans[0][2] is None and data[0][2].spans[0][2]==b"image"
        calls.append(op)
        return [dict(failed=[],stats={})]*2
    v.group=SimpleNamespace(call=call)
    visual=SimpleNamespace(tokens=12,spans=[(0,b"key",b"image",128,96)])
    v.settings=dict(patch_size=16,merge_size=2)
    v.placement="owner"
    v.active=12
    assert v.bind_many([(visual,lambda:False)])=={}
    v.release(visual)
    assert calls==['images','release_image'] and not v.active
