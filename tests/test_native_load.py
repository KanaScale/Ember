"""CPU checks for model-independent LOAD and failure before DMA."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ember.execution.startup import StartupPlan
from ember.weights.weight_layout import WeightLayout
from tests.test_resource_schema import scope
from tests.test_weight_layout import AlignedCPUProvider


def pair(tied=True):
    model = nn.Module()
    model.left = nn.Linear(8, 8, device='meta', dtype=torch.bfloat16, bias=False)
    model.right = nn.Linear(8, 8, device='meta', dtype=torch.bfloat16, bias=False)
    if tied:
        model.right.weight = model.left.weight
    return model


def test_archived_tied_root_lease_and_identity():
    original = pair()
    owner = WeightLayout(original, scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    saved = owner.description()
    # Only canonical parameter names are required in the pointer manifest.
    addresses = {'weight:left.weight': original.left.weight.data_ptr()}
    restored = WeightLayout.restore(saved, addresses)
    provider = AlignedCPUProvider('cpu')
    backing = owner.bound.bind('weights.storage')[0]
    from ember.resources.resource_manifest import Allocation
    provider.allocate = lambda spec, sc: Allocation(backing.data_ptr(), spec.nbytes, backing, sc)
    restored.allocate(scope(), 'cpu', provider=provider)
    with pytest.raises(ValueError, match='alias'):
        restored.attach(pair(False))
    current = pair()
    restored.attach(current)
    assert current.left.weight is current.right.weight
    assert current.left.weight.data_ptr() == original.left.weight.data_ptr()
    restored.pin_graph(1)
    with pytest.raises(RuntimeError):
        restored.close()
    restored.unpin_graph(1)
    restored.close()
    owner.close()


def test_bad_relocation_and_ranges():
    model = pair(False)
    weights = WeightLayout(model, scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    s = weights.description()
    addresses = {'weight:' + n: p.data_ptr() for n, p in model.named_parameters()}
    wrong = WeightLayout.restore(s, addresses)
    with pytest.raises(ValueError, match='base'):
        wrong.allocate(scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    with pytest.raises(ValueError, match='addresses'):
        WeightLayout.restore(s, {**addresses, 'weight:right.weight': 1234})
    broken = deepcopy(s)
    broken['views']['left.weight']['offset'] = s['plan']['slots'][0]['nbytes']
    with pytest.raises(ValueError, match='view'):
        WeightLayout.restore(broken, addresses)
    broken = deepcopy(s)
    broken['plan']['bindings'][1][2] = 256
    with pytest.raises(ValueError, match='layout'):
        WeightLayout.restore(broken, addresses)
    weights.close()


def test_restore_selection(monkeypatch):
    plan = SimpleNamespace(read_files=True, on_storage=True, native_library='x')
    config = SimpleNamespace(weight_packing=True)
    monkeypatch.setenv('EMBER_WEIGHT_RESTORE', 'root')
    monkeypatch.delenv('EMBER_WEIGHT_TRANSFER_PLAN', raising=False)
    choose = StartupPlan.weight_restore
    assert choose(plan, config, ('sha',), 0, None)[0] == 'root'
    assert choose(plan, config, (), 0, None)[0] == 'model'
    assert choose(plan, config, ('sha',), 0, object())[0] == 'model'
    config.weight_packing = False
    assert choose(plan, config, ('sha',), 0, None)[0] == 'model'
