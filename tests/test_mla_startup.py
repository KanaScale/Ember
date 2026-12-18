from hashlib import sha256
from types import SimpleNamespace
import pytest
import torch

from ember.execution.mla_startup import MLAOperators


def test_mla_cubin_contract(tmp_path):
    kernels = {}
    for name in MLAOperators.names:
        data = name.encode()
        (tmp_path/(name+'.cubin')).write_bytes(data)
        kernels[name] = dict(sha256=sha256(data).hexdigest())
    ops = MLAOperators(tmp_path,dict(kernels=kernels))
    calls = []
    ops._run = lambda name,rows,heads,types,args: calls.append((name,rows,heads,len(types),len(args)))
    q = torch.randn(3,10,32)
    cache = SimpleNamespace(rope=q,latent=q,layout=SimpleNamespace(stored_rope=64))
    assert ops.prepare(q,q,q,(q,q),q,cache,0).shape==(3,10,64)
    assert calls==[('mla',3,11,11,11)]
    (tmp_path/'mla.cubin').write_bytes(b'incorrect')
    with pytest.raises(ValueError,match='checksum'):
        MLAOperators(tmp_path,dict(kernels=kernels))
    del kernels['mla']
    with pytest.raises(ValueError,match='incomplete'):
        MLAOperators(tmp_path,dict(kernels=kernels))
