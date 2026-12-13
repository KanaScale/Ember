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
