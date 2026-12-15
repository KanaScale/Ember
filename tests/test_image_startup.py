"""CPU checks for image kernel identities, grid binding and two independent TP planes."""
from hashlib import sha256
from types import SimpleNamespace
import sys

import pytest
import torch

from ember.distributed.collective import Collective
from ember.execution.image_startup import Operators


def test_independent_image_launch_grid(tmp_path):
    manifests = {}
    for name in ('candidate', 'select', 'qkv', 'kv'):
        binary = name.encode()
        (tmp_path/(name+'.cubin')).write_bytes(binary)
        manifests[name] = dict(sha256=sha256(binary).hexdigest())
    ops = Operators(tmp_path, dict(kernels=manifests))
    calls = []
    ops._run = lambda name, x, y, types, args: calls.append((name, x, y, len(types), len(args)))
    x = torch.empty(3, 4, dtype=torch.bfloat16)
    ids = torch.zeros(3, dtype=torch.long)
    qkv = (x, x, x, ids, ids, x, x, 2, 1, 1, 1e-6, 10000.)
    assert ops.prepare(*qkv).shape == (3, 2, 1)
    assert not ops.prepare(*qkv, kv_only=True).numel()
    assert ops.local_candidate(x, 0, 4).shape == (3, 4)
    assert ops.select_candidates(torch.empty((4, 3, 4))).shape == (3,)
    # K and V are written together by the same KV head program.
    assert calls == [('qkv', 3, 3, 10, 10), ('kv', 3, 1, 10, 10),
                     ('candidate', 3, 1, 4, 4), ('select', 3, 1, 4, 4)]
    (tmp_path/'select.cubin').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        Operators(tmp_path, dict(kernels=manifests))
    del manifests['select']
    with pytest.raises(ValueError, match='incomplete'):
        Operators(tmp_path, dict(kernels=manifests))


def _group():
    return Collective(None, 105, topology=(1, 4), fastpath=True, pack_gather=True,
                      gather_capacity=16, gather_dtype=torch.float32)


def test_packed_plane_and_rejection_before_allocation(monkeypatch):
    group = _group()
    layout = group._image_layout()
    assert layout['offset'] == 112 and layout['elements'] == 144
    monkeypatch.setitem(sys.modules, 'foundry', SimpleNamespace(get_current_alloc_offset=lambda: 0))
    with pytest.raises(ValueError, match='layout'):
        group.prepare(saved=dict(layout=dict(layout, offset=104)))
    assert group.buffer is None
    group.pack_gather = False
    with pytest.raises(ValueError, match='packed'):
        group._image_layout()


def test_restore_validates_fresh_peers_and_scratch_lifetime(monkeypatch):
    import contextlib
    from ember.distributed import collective as tp

    cursor = iter((10, 22))
    monkeypatch.setitem(sys.modules, 'foundry', SimpleNamespace(get_current_alloc_offset=lambda: next(cursor)))
    group = _group()
    group.group = SimpleNamespace(group_name='test')
    storage = torch.empty(144, dtype=torch.bfloat16)
    handle = SimpleNamespace(multicast_ptr=8, buffer_ptrs_dev=16, signal_pad_ptrs_dev=24)
    pointers = {'tp:buffer': storage.data_ptr(), 'tp:gather': storage.data_ptr()+224,
                'tp:multicast': 8, 'tp:peer_table': 16, 'tp:signal_table': 24,
                'tp:gather_multicast': 8, 'tp:gather_peer_table': 16, 'tp:gather_signal_table': 24}
    plan = dict(layout=group._image_layout(), routes=dict(group.routes(), gather='multimem'),
                pointers=pointers, start_offset=10, ready_offset=22)
    monkeypatch.setattr(tp.symm, 'empty', lambda *a, **k: storage)
    monkeypatch.setattr(tp.symm, 'rendezvous', lambda *a, **k: handle)
    monkeypatch.setattr(torch.cuda, 'stream', lambda *a: contextlib.nullcontext())
    alloc = torch.empty
    monkeypatch.setattr(torch, 'empty', lambda shape, dtype, device: alloc(shape, dtype=dtype))
    group.prepare(saved=plan)
    assert group.handle is handle and group.gather_handle is handle
    assert group.prepare_seconds['warmup'] == 0
    assert not storage.count_nonzero()
    cursor = iter((10, 23))
    other = _group()
    other.group = group.group
    with pytest.raises(ValueError, match='cursor'):
        other.prepare(saved=plan)
    cursor = iter((10, 22))
    handle.buffer_ptrs_dev = 32
    moved = _group()
    moved.group = group.group
    with pytest.raises(ValueError, match='mapping'):
        moved.prepare(saved=plan)
