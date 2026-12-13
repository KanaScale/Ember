"""Extract only graph-63 norm activation offsets from the representative v2.

The old absolute values are observations used to identify ABI pointer roles.
The output contains offsets and semantic weight names, never target-rank bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

from ember.research.graph63_activation_layout import (
    REGION_BASE, START_OFFSET, FINAL_OFFSET, LAYOUT_SHA256,
)
from ember.research.graph63_missing_calls import ABI_SIZES
from ember.research.representative_graph_source import read_representative_graph


REPRESENTATIVE_SHA256 = '24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef'


def _section(raw: bytes, index: int) -> bytes:
    kind, pad, start, size = struct.unpack_from('<IIQQ', raw, 64 + 24 * index)
    if kind != index or pad or start + size > len(raw):
        raise ValueError('invalid representative v2 section')
    return raw[start:start + size]


def _arguments(raw: bytes, wanted: set[int]) -> dict[int, tuple[bytes, ...]]:
    nodes, indices, data = (_section(raw, i) for i in (1, 3, 4))
    result = {}
    for offset in range(0, len(nodes), 168):
        node_id, kind = struct.unpack_from('<IB', nodes, offset)
        if node_id not in wanted:
            continue
        if kind != 0:
            raise ValueError('representative norm node is not a kernel')
        index_offset, count, extra_offset, extra_size = struct.unpack_from(
            '<4I', nodes, offset + 128)
        if extra_offset != 0xffffffff or extra_size:
            raise ValueError('graph-63 representative norm source requires params mode')
        args = []
        for i in range(count):
            start, size = struct.unpack_from('<II', indices, index_offset + 8 * i)
            args.append(data[start:start + size])
        result[node_id] = tuple(args)
    return result


def _mapped_offset(pointer: int, ranges: list) -> int:
    offset = pointer - REGION_BASE
    if (not START_OFFSET <= offset < FINAL_OFFSET
            or not any(start <= offset and offset + 10240 <= start + size
                       for start, size in ranges)):
        raise ValueError('representative norm pointer is outside shared activation layout')
    return offset


def _weight_name(family: str, ordinal: int) -> str:
    if family == 'rmsnorm' and ordinal == 0:
        return 'model.layers.0.input_layernorm.weight'
    if family != 'fused_rmsnorm' or not 0 <= ordinal < 128:
        raise ValueError('unexpected norm semantic ordinal')
    if ordinal == 127:
        return 'model.norm.weight'
    if ordinal % 2 == 0:
        return f'model.layers.{ordinal // 2}.post_attention_layernorm.weight'
    return f'model.layers.{(ordinal + 1) // 2}.input_layernorm.weight'


def extract_norm_offsets(graph: Path, recipe_bytes: bytes,
                         layout_bytes: bytes) -> dict:
    raw = Path(graph).read_bytes()
    if (hashlib.sha256(raw).hexdigest() != REPRESENTATIVE_SHA256
            or hashlib.sha256(layout_bytes).hexdigest() != LAYOUT_SHA256):
        raise ValueError('unqualified representative norm structure/layout')
    structure = read_representative_graph(graph, representative_rank=0)
    if len(structure.nodes) != 1095 or len(structure.edges) != 1094:
        raise ValueError('graph-63 representative topology changed')
    layout = json.loads(layout_bytes)
    recipe = json.loads(recipe_bytes)
    if (recipe.get('version') != 1 or recipe.get('graph_index') != 63
            or recipe.get('status') != 'representative_semantic_recipes'):
        raise ValueError('unqualified representative norm recipe')
    wanted = {row['node_id'] for row in recipe['calls']
              if row['family'] in ('rmsnorm', 'fused_rmsnorm')}
    args = _arguments(raw, wanted)
    result = []
    for row in recipe['calls']:
        family = row['family']
        if family not in ('rmsnorm', 'fused_rmsnorm'):
            continue
        node_id = row['node_id']
        params = args[node_id]
        if tuple(map(len, params)) != ABI_SIZES[family]:
            raise ValueError('representative norm ABI size changed')
        weight_index = 1 if family == 'rmsnorm' else 2
        weight_observed = int.from_bytes(params[weight_index], 'little')
        if weight_observed != row['call_metadata']['weight']['address_observation_only']:
            raise ValueError('representative norm weight/source correspondence changed')
        record = dict(node_id=node_id, family=family, call_id=row['call_id'],
                      epsilon=row['call_metadata']['epsilon'],
                      weight_name=_weight_name(family, row['family_ordinal']),
                      input_offset=_mapped_offset(int.from_bytes(params[0][:8], 'little'),
                                                  layout['live_ranges']))
        role = 'output_offset' if family == 'rmsnorm' else 'residual_offset'
        pointer = int.from_bytes(params[2 if family == 'rmsnorm' else 1][:8],
                                 'little')
        record[role] = _mapped_offset(pointer, layout['live_ranges'])
        result.append(record)
    if (len(result) != 129 or len({r['node_id'] for r in result}) != 129
            or len({r['weight_name'] for r in result}) != 129):
        raise ValueError('incomplete graph-63 norm semantic source')
    return dict(version=1, graph_index=63,
                status='representative_pointer_offsets_only',
                representative_sha256=REPRESENTATIVE_SHA256,
                recipe_sha256=hashlib.sha256(recipe_bytes).hexdigest(),
                layout_sha256=LAYOUT_SHA256, calls=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('layout', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = extract_norm_offsets(args.graph, args.recipe.read_bytes(),
                                  args.layout.read_bytes())
    if args.output.exists():
        raise ValueError('refuse to overwrite norm source artifact')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(source, indent=2) + '\n')
    print(len(source['calls']))
