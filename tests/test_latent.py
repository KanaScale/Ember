import json
from types import SimpleNamespace

import pytest
import torch

from ember.cache.latent import LatentLayout, LatentKVStore, LatentBatch
from experiments.latent_checks import compare


def test_latent_pages_and_projection():
    result = compare('cpu')
    p = LatentLayout.restore(json.loads(json.dumps(result['contract'])))
    assert sum(r.storage.nbytes for r in p.resources())==result['kv_bytes']<result['expanded_bytes']
    with pytest.raises(ValueError):
        LatentLayout.restore(dict(result['contract'],version=2))
    cache = LatentKVStore(p,device='cpu')
    a,b = torch.randn(2,p.rank),torch.randn(2,p.rope_dim)
    cache.write(0,torch.tensor([16,17]),a,b)
    cache.copy_pages([SimpleNamespace(source=1,destination=3,tokens=2)])
    c,r = cache.paged(0)
    assert torch.equal(c[3,:2],a) and torch.equal(r[3,:2],b)
    assert not c[3,2:].any() and not r[3,2:].any()
    with pytest.raises(ValueError):
        LatentBatch(p,graph_batch=1)
    batch = LatentBatch(p)
    for table in ((),(1,),(1,p.blocks),(0,1)):
        with pytest.raises(ValueError):
            batch.plan([SimpleNamespace(start=16,token_ids=(1,))],[table])
