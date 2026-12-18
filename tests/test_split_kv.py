import json
from types import SimpleNamespace
import torch
import pytest

from ember.cache.latent import LatentLayout,LatentKVStore
from ember.cache.split_kv import SplitKVPlan
from ember.cache.kv_residency import KVResidencyTracker


@pytest.mark.parametrize('layers,widths',[(62,(256,64)),(32,(128,64)),(7,(512,32))])
def test_split_ranges_and_leases(layers,widths):
    p = LatentLayout(layers,32769,16,10,*widths,128,64)
    plan = SplitKVPlan.build(p.geometry,widths,2,2**21)
    assert json.loads(json.dumps(plan.description()))==plan.description()
    ends = sorted(r for i in range(plan.groups) for r in plan.ranges(i))
    pos = 0
    for start,length in ends:
        assert start==pos and length%plan.granularity==0
        pos += length
    assert pos==plan.virtual_bytes and plan.blocks_per_group*layers*sum(widths)*32==plan.group_bytes
    tracker = KVResidencyTracker(plan.blocks_per_group)
    tracker.retain(plan.blocks_per_group)
    assert tracker.take()==dict(commit=[1],release=[])
    tracker.drop(plan.blocks_per_group)
    assert tracker.take()==dict(commit=[],release=[1])


def test_fixed_mla_keeps_discard_contract():
    from ember.resources.execution_resources import ExecutionResources
    from tests.test_resource_schema import scope
    cache = LatentKVStore(LatentLayout(2,4,4,2,8,4,8,4,'float32'),device='cpu')
    resources = ExecutionResources(scope())
    cache.register_resources(resources)
    assert all(s.restore_content=='discard' for s in resources.specs)
    assert set(resources.contracts)=={'latent_kv'}


def test_paged_writes_and_private_copy():
    layout = LatentLayout(3,6,4,2,8,4,8,4,'float32')
    plan = SplitKVPlan.build(layout.geometry,(8,4),4,64)
    raw = torch.zeros(plan.virtual_bytes//4)
    kv = LatentKVStore(layout,device='cpu')
    kv.virtual = plan
    kv.latent,kv.rope = plan.views(raw)
    slots = torch.tensor([4,5,12,13,23])
    for layer in range(layout.layers):
        x,y = torch.randn(5,8),torch.randn(5,4)
        kv.write(layer,slots,x,y)
        for t,v in zip(kv.paged(layer),(x,y)):
            assert torch.equal(t[slots//4,slots%4],v)
            # Same pointer plus row index as the fused write ABI.
            flat = raw[t.storage_offset():]
            assert torch.equal(flat[plan.write_slots(slots)[:,None]*v.shape[1]+torch.arange(v.shape[1])],v)
    kv.copy_pages([SimpleNamespace(source=1,destination=2,tokens=2)])
    for t in (kv.latent,kv.rope):
        assert torch.equal(t[:,1,:2],t[:,2,:2]) and not t[:,2,2:].any()
        assert not t[:,0].any()
