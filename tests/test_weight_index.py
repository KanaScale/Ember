"""Byte-exact equivalence of indexed views and the model's normal shard generator."""
import ctypes as ct
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ember.models.dense_tp import allocate_dense_tp, checkpoint_shards
from ember.models.expert_parallel import ExpertParallelMLP
from ember.weights.weight_index import WeightIndex, IndexedWeights
from tests.test_expert_parallel import config, LocalCollective
from tests.test_weight_layout import checkpoint


def verify(root, model, group, **options):
    params = dict(model.named_parameters())
    builder = WeightIndex(model, root, group.rank, group.world_size)
    for name, rows, tensor, pad in checkpoint_shards(root, model, group, weight_index=builder, **options):
        dest = params[name].data[rows]
        if pad:
            dest.zero_()
        dest[:tensor.size(0)].copy_(tensor)
    expected = [p.detach().clone() for p in params.values()]
    for p in params.values():
        p.data.fill_(42)
    stamp = builder.write(root)
    loaded = IndexedWeights(root, root, model, group.rank, group.world_size, stamp['sha256'])
    entries, gates = loaded.bind(1 << 20)
    for i, op in enumerate(entries):
        for row in range(op.rows):
            target = op.dst + row * op.width
            paired = gates is not None and gates[i]
            ct.memmove(target, op.src + row * op.pitch, op.pitch if paired else op.width)
            if paired:
                ct.memmove(target + op.pitch, gates[i] + row * op.pitch, op.pitch)
        if op.padding:
            ct.memset(op.dst + op.rows * op.width, 0, op.padding)
    for p, ref in zip(params.values(), expected):
        torch.testing.assert_close(p, ref, rtol=0, atol=0)
    import os
    if hasattr(os, 'pread'):
        try:
            bound, partners, spans = loaded.bind_files(1 << 20)
            for i, (op, original, span) in enumerate(zip(bound, entries, spans)):
                assert not op.src and op.dst == original.dst
                for row in range(op.rows):
                    offset = row * op.pitch
                    n = min(op.width, op.pitch)
                    assert os.pread(span.fd, n, span.offset + offset) == ct.string_at(original.src + offset, n)
                    if gates is not None and gates[i]:
                        gate = partners[i]
                        assert os.pread(gate.fd, n, gate.offset + offset) == ct.string_at(gates[i] + offset, n)
        finally:
            loaded.close()
        assert all(f.closed for f in loaded._readers)
    manifest = root / 'weight-index.json'
    manifest.write_bytes(manifest.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum'):
        loaded.bind(1 << 20)


@pytest.mark.parametrize('rank,width', [(0, 1), (3, 4)])
def test_dense_index(tmp_path, rank, width):
    cfg = checkpoint(tmp_path)
    from safetensors.torch import load_file
    file = tmp_path / 'model.safetensors'
    tensors = {k: v.bfloat16() for k, v in load_file(file).items()}
    save_file(tensors, file)
    group = SimpleNamespace(rank=rank, world_size=width)
    model = allocate_dense_tp(cfg, group, device='cpu', dtype=torch.bfloat16, decode_fastpath=True)
    verify(tmp_path, model, group, decode_fastpath=True)


def test_expert_pairs_across_files(tmp_path):
    c = config(moe_intermediate_size=64)
    group = LocalCollective(1)
    owner = torch.nn.Module()
    owner.config = c
    owner.model = torch.nn.Module()
    owner.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    owner.model.layers[0].mlp = ExpertParallelMLP(c, group, fused_moe=True).bfloat16()
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen3_moe'}))
    tensors = {'model.layers.0.mlp.gate.weight': torch.randn(c.num_experts, c.hidden_size).bfloat16()}
    for part in ('gate', 'up', 'down'):
        for i in range(c.num_experts):
            key = f'model.layers.0.mlp.experts.{i}.{part}_proj.weight'
            tensors[key] = torch.randn((8, 64) if part == 'down' else (64, 8)).bfloat16()
        save_file(tensors, tmp_path / (part + '.safetensors'))
        tensors = {}
    verify(tmp_path, owner, group)



def test_transfer_extents():
    from ember.weights.weight_transfer import compile_reads, _ranges
    source = dict(shards=[['a', 100, 0], ['b', 100, 0]])
    params = dict(t=torch.empty(24, dtype=torch.bfloat16))
    ops = [['a', 4, 't', 4, 2, 2, 2, 0, None],
           ['a', 0, 't', 0, 2, 2, 2, 0, None],
           ['b', 0, 't', 8, 2, 4, 8, 2, None],
           ['a', 24, 't', 22, 3, 8, 4, 0, ['b', 42]]]
    ranges = _ranges(params, source, ops, {'t': {'offset': 0}})
    assert len(ranges) == 3 + 1  # two contiguous reads merged, one explicit zero range
    rows = compile_reads(ranges, 12)
    assert [(r[0], r[1], r[-1]) for r in rows] == [
        (0, 8, 0), (8, 4, 12), (12, 4, 4), (16, 2, 0),
        (22, 8, 8), (30, 8, 8), (38, 8, 8)]
    assert rows[2][5] == 8
    assert rows[-1][5:8] == [32, 2, 50]
    with pytest.raises(ValueError, match='overlapping'):
        _ranges(params, source, ops * 2, {'t': {'offset': 0}})
    with pytest.raises(ValueError, match='outside'):
        _ranges(params, source, [['a', 96, 't', 0, 3, 2, 2, 0, None]], {'t': {'offset': 0}})


@pytest.mark.parametrize('rank,width,mode', [(0, 1, 'model'), (3, 4, 'model'),
                                             (0, 1, 'host'), (3, 4, 'root')])
def test_packed_checkpoint_plan(tmp_path, monkeypatch, rank, width, mode):
    import os
    from safetensors.torch import load_file
    from ember.weights.weight_transfer import READ, SLOT_BYTES
    from tests.test_resource_schema import scope
    from tests.test_weight_layout import AlignedCPUProvider
    monkeypatch.setattr('ember.weights.weight_layout.TensorSlotProvider', AlignedCPUProvider)
    monkeypatch.setattr('ember.resources.resource_runtime.workspace_scope', scope)
    cfg = checkpoint(tmp_path)
    path = tmp_path / 'model.safetensors'
    save_file({k: v.bfloat16() for k, v in load_file(path).items()}, path)
    group = SimpleNamespace(rank=rank, world_size=width)
    model = allocate_dense_tp(cfg, group, device='cpu', dtype=torch.bfloat16, decode_fastpath=True,
                              weight_packing=True)
    builder = WeightIndex(model, tmp_path, rank, width)
    params = dict(model.named_parameters())
    for name, rows, tensor, pad in checkpoint_shards(tmp_path, model, group, weight_index=builder,
                                                    decode_fastpath=True):
        dst = params[name].data[rows]
        if pad:
            dst.zero_()
        dst[:tensor.size(0)].copy_(tensor)
    ref = [p.detach().clone() for p in params.values()]
    for p in params.values():
        p.data.fill_(42)
    stamp = builder.write(tmp_path)
    reader = IndexedWeights(tmp_path, tmp_path, model, rank, width, stamp['sha256'],
                            stamp['transfer']['sha256'])
    layout = model.weight_layout
    if mode != 'model':
        reader.prepare_host(SLOT_BYTES, layout.views)
    if mode == 'root':
        from ember.weights.weight_layout import WeightLayout
        from ember.resources.resource_manifest import Allocation
        # Give LOAD a new CPU root and pass the corresponding rebased SAVE addresses.
        root = layout.bound.bind('weights.storage')[0]
        storage = AlignedCPUProvider('cpu').allocate(layout.plan.slots[0], scope()).owner
        pointers = {'weight:' + name: storage.data_ptr() + view['offset']
                    for name, view in layout.views.items()}
        saved = layout.description()
        layout = WeightLayout.restore(saved, pointers)
        provider = AlignedCPUProvider('cpu')
        provider.allocate = lambda spec, sc: Allocation(storage.data_ptr(), spec.nbytes, storage, sc)
        layout.allocate(scope(), 'cpu', provider=provider)
        assert root.data_ptr() != storage.data_ptr()
        reader.model = None
    try:
        if mode == 'root':
            data, count, base, size, files, _ = reader.bind_plan(SLOT_BYTES, None, layout)
        else:
            data, count, base, size, files, _ = reader.bind_plan(SLOT_BYTES, params)
        assert count == stamp['transfer']['fragments']
        slot = bytearray()
        for dst, n, row, pitch, i, off, pair, gate, copy in READ.iter_unpack(data):
            assert not pair and dst + n <= size
            if not row:
                assert not slot
                ct.memset(base + dst, 0, n)
                continue
            os.lseek(files[i].fd, off, os.SEEK_SET)
            src = os.read(files[i].fd, (n // row - 1) * pitch + row)
            slot.extend(src if row == pitch else b''.join(
                src[pos:pos+row] for pos in range(0, len(src), pitch)))
            if copy:
                assert copy == len(slot) <= SLOT_BYTES
                ct.memmove(base + dst + n - copy, bytes(slot), copy)
                slot.clear()
        assert not slot
        if mode == 'root':
            # Construct the model only after the entire transfer has completed.
            new = allocate_dense_tp(cfg, group, device='cpu', dtype=torch.bfloat16, decode_fastpath=True,
                                    weight_packing=True, weight_layout=layout)
            params = dict(new.named_parameters())
            assert layout.description() == saved
            assert all(p.data_ptr() == pointers['weight:' + k] for k, p in params.items())
        for p, expected in zip(params.values(), ref):
            torch.testing.assert_close(p, expected, rtol=0, atol=0)
        if mode == 'root':
            layout.close()
            return
        with pytest.raises(ValueError, match='layout'):
            reader.bind_plan(SLOT_BYTES // 2, params)
        with pytest.raises(ValueError, match='parameter'):
            reader.bind_plan(SLOT_BYTES, {k: v.clone() for k, v in params.items()})
        if mode == 'host':
            reader.close()
            assert all(f.closed for f in reader._readers)
        (tmp_path/'weight-transfer.bin').write_bytes(data)
        with pytest.raises(ValueError, match='checksum'):
            reader.bind_plan(SLOT_BYTES, params)
    finally:
        reader.close()
        model.weight_layout.close()
