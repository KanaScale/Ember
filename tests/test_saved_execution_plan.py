"""Validate rank-local SAVE/LOAD contracts without a CUDA driver."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ember.graphs.graph_manager import GraphManager
from ember.graphs.persistence import RankArchive
from ember.resources.execution_resources import ExecutionResources
from ember.resources.resource_manifest import StorageSpec, _ordered
from tests.test_resource_schema import scope


def resources(t, generation, bucket=4):
    res = ExecutionResources(scope(generation))
    res.tensor('weight', t, owner='model', content='reload')
    res.tensor('strided', t[:, 1::2], owner='input', bucket=bucket)
    res.tensor('other', torch.empty(3), owner='input', bucket=1)
    res.tensor('empty', torch.empty(0, 2), owner='model')
    res.handle('current', object(), owner='comm', pointers={'peer': id(t)})
    return res


def test_binding_archive_uses_new_owners_and_preserves_wire_contract():
    x, y = torch.randn(4, 6), torch.randn(4, 6)
    a, b = resources(x, 'save'), resources(y, 'load')
    a.seal()
    manifest = json.loads(json.dumps(a.description()))
    with patch('ember.resources.execution_resources.compile_plan', side_effect=AssertionError):
        b.seal(manifest['plan'])
    assert a.digest == b.digest and b.description() == manifest
    assert b.addresses() != a.addresses()
    assert b.bound.addresses()['strided'] == y[:, 1::2].data_ptr()
    assert b.bound._external['current'] is b.handles['current']
    with pytest.raises(RuntimeError, match='not ready'):
        b.bound.require(b.ready_requirements, b.scope)
    b.publish_ready()
    b.pin_graph(4)
    assert 'storage:other' not in b.bound._pins['4']
    with pytest.raises(RuntimeError, match='graphs still'):
        b.close()
    b.unpin_graph(4)
    b.close()
    a.close()


@pytest.mark.parametrize('change', ['strategy','slot','offset','root','duplicate','missing'])
def test_refuse_invalid_plan(change):
    a = resources(torch.empty(4, 6), 'source')
    a.seal()
    plan = deepcopy(a.description()['plan'])
    if change == 'strategy':
        plan['strategy'] = 'shared-scratch'
    elif change == 'slot':
        plan['slots'][0]['nbytes'] += 4
    elif change == 'offset':
        plan['bindings'][2][2] += 4
    elif change == 'root':
        plan['bindings'][2][1] = 'storage:other'
    elif change == 'duplicate':
        plan['bindings'][1] = plan['bindings'][0]
    else:
        plan['bindings'].pop()
    b = resources(torch.empty(4, 6), 'load')
    with pytest.raises(ValueError):
        b.seal(plan)
    assert b.bound is None
    a.close()


def test_snapshot_single_use_and_replacement(tmp_path):
    file = tmp_path/'ember.json'
    file.write_text(json.dumps(dict(format_version=2,runtime_identity={'build':'test'})))
    with patch('ember.graphs.persistence.foundry_runtime_identity', return_value={'build':'test'}) as check:
        a = RankArchive(tmp_path)
        a.verify()
        assert a.consume(tmp_path)['format_version']==2
        with pytest.raises(ValueError):
            a.consume(tmp_path)
        check.assert_called_once()
        b = RankArchive(tmp_path)
        b.verify()
        new = tmp_path/'new'
        new.write_bytes(file.read_bytes())
        new.replace(file)
        with pytest.raises(ValueError, match='changed'):
            b.consume(tmp_path)


def test_storage_order_is_stable_with_forward_and_nested_aliases():
    def s(name, parent=None):
        return StorageSpec(name, 16, 'uint8', alias_of=parent)
    seq = [s('c','b'),s('d','e'),s('a'),s('b','a'),s('e')]
    assert [x.name for x in _ordered(seq)] == ['a','e','d','b','c']


@pytest.mark.parametrize('direct', [False, True])
def test_graph_manager_verifies_live_view_before_foundry(monkeypatch, tmp_path, direct):
    src = resources(torch.empty(4, 6), 'one')
    src.seal()
    saved = json.loads(json.dumps(src.description()))
    manager = object.__new__(GraphManager)
    manager.mode, manager.archive, manager.entries = 'load', tmp_path, {}
    manager.materialize_seconds = {}
    manager.prefill_graphs = None
    manager.archive_snapshot = SimpleNamespace(consume=lambda _: {'execution_resources':saved})
    live = resources(torch.empty(4, 6), 'two')
    # Same slot, extent and offset. View metadata must still be compared.
    live.views['strided']['stride'][1] = 3
    manager.execution = SimpleNamespace(resources=live, workspace_plan=SimpleNamespace(digest='test'),
        bind_execution_resources=lambda entries, **kwargs: live.seal(**kwargs))
    monkeypatch.setenv('EMBER_LOAD_BINDINGS', str(int(direct)))
    def checked(identity, *, record, **kwargs):
        assert identity['execution_resources'] != src.digest
        assert record['execution_resources'] == saved
    manager._materialize = checked
    manager.materialize({})
    assert manager.materialize_seconds['execution_binding_source'] == ('archive' if direct else 'compiled')
    live.close()
    src.close()
