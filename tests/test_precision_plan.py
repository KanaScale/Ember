import json

import pytest
import torch

from ember.distributed.config import ParallelConfig
from ember.models.adapter import validate_model_execution
from ember.models.weight_only import WeightOnlyLinear,bind_w8a8


def test_w8a8_identity(tmp_path):
    cfg = ParallelConfig('unused',w8a8=True)
    assert cfg.compatibility()['w8a8']
    assert 'w8a8' not in ParallelConfig('unused').compatibility()
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=dict(configuration=cfg.compatibility()))))
    assert ParallelConfig('unused',mode='load',archive=str(tmp_path)).w8a8
    with pytest.raises(ValueError,match='W8A8'):
        validate_model_execution(cfg,{'model_type':'qwen3'})
    with pytest.raises(ValueError,match='W8A8'):
        validate_model_execution(cfg,{'quantization_config':dict(format='int4',group_size=128)})
    m = WeightOnlyLinear(torch.nn.Linear(64,32,bias=False),dict(format='int8',group_size=32))
    before = [p.data_ptr() for p in m.parameters()]
    assert bind_w8a8(m)['projections']==1 and 'w8a8' in m.packed_operator
    assert [p.data_ptr() for p in m.parameters()]==before


def test_kv_storage_and_copy(tmp_path):
    from types import SimpleNamespace
    from ember.cache.kv_cache import CacheGeometry, PagedKVStore, kv_resource_specs
    assert 'kv_dtype' not in ParallelConfig('unused').compatibility()
    with pytest.raises(ValueError,match='FP8 KV'):
        ParallelConfig('unused',kv_dtype='fp8')
    opts = dict(decode_fastpath=True,optimized=True)
    cfg = ParallelConfig('unused',kv_dtype='fp8',**opts)
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=dict(configuration=cfg.compatibility()))))
    assert ParallelConfig('unused',mode='load',archive=str(tmp_path),**opts).kv_dtype=='fp8'
    geom = CacheGeometry(2,5,4,2,8)
    cache = PagedKVStore(geom,device='cpu',dtype=torch.bfloat16,kv_dtype=torch.float8_e4m3fn)
    assert cache.key.nbytes==kv_resource_specs(geom,'float8_e4m3fn')[0].storage.nbytes
    assert cache.key.nbytes*2==kv_resource_specs(geom,'bfloat16')[0].storage.nbytes
    x = torch.linspace(-500,500,48).reshape(3,2,8).bfloat16()
    cache.write(1,torch.tensor([4,5,6]),x,-x)
    cache.copy_pages([SimpleNamespace(source=1,destination=3,tokens=3)])
    k,v = cache.read(1,torch.tensor([[12,13,14]]))
    assert k.dtype==torch.bfloat16
    assert torch.equal(k[0],x.clamp(-448,448).to(torch.float8_e4m3fn).bfloat16())
    assert torch.equal(v,-k)
    assert not cache.paged(1)[0][3,3].float().any()
