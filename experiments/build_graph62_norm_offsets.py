"""Extract only batch-2 norm activation offsets from a qualified representative."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

from ember.research.graph63_activation_layout import REGION_BASE, LAYOUT_SHA256
from ember.research.graph63_missing_calls import ABI_SIZES
from experiments.graph63_representative_norm_source import _arguments, _weight_name

GRAPH_SHA256 = '4b9ada287475f0e3d7ff0963a2443615c2989f4d5abb1f2a64f3fb8e60985e0c'
RECIPE_SHA256 = 'a48a13d755a05813c3727df0de097d11ea46de76746c059c2f5fded6cc8aa4f8'
GRAPH56_SHA256 = 'da14b525e9ea6fe416d7ce4546f5461b6a86cf455ac1c0cd457767527405eed5'
RECIPE56_SHA256 = 'e0a40e69eee30647e15c989afbc6e30b6eeca942bfd549a3e106942dc3691174'


def build(graph_bytes: bytes, recipe_bytes: bytes, layout_bytes: bytes,
          *, graph_index: int = 62) -> dict:
    if graph_index not in (62, 56, 25, 0):
        raise ValueError('unsupported norm offset graph')
    graph_sha = GRAPH_SHA256 if graph_index == 62 else GRAPH56_SHA256
    recipe_sha = RECIPE_SHA256 if graph_index == 62 else RECIPE56_SHA256
    if graph_index == 25:
        graph_sha = '53df967d0a832dafbb8eb60da659cbf33c17fa435229806c03eb6299f6b1d694'
        recipe_sha = 'f56d5b397e6804a8aabb676b066847cb7d6a1c9dbb8422d468b5a939a481106f'
    if graph_index == 0:
        graph_sha = '49dcfe56a4d2ff5b80007bf87219ce929a9bb19cfe884ff8f67b80f1c36feafd'
        recipe_sha = '9910b53f5aa16f46dc71e3de3c3d44bd2bf18c8d22f2f855d4f52d4874d2c7c0'
    batch_size = 64 - graph_index
    if tuple(hashlib.sha256(x).hexdigest() for x in
             (graph_bytes, recipe_bytes, layout_bytes)) != (
             graph_sha, recipe_sha, LAYOUT_SHA256):
        raise ValueError('unqualified batch-2 norm source')
    recipe, layout = json.loads(recipe_bytes), json.loads(layout_bytes)
    rows = [row for row in recipe['calls']
            if row['family'] in ('rmsnorm', 'fused_rmsnorm')]
    if (recipe.get('graph_index') != graph_index or len(rows) != 129
            or len({row['node_id'] for row in rows}) != 129):
        raise ValueError('incomplete batch-2 norm source')
    params = _arguments(graph_bytes, {row['node_id'] for row in rows})
    ranges = layout['live_ranges']

    def offset(blob):
        value = int.from_bytes(blob[:8], 'little') - REGION_BASE
        if not any(start <= value and value + 10240 * batch_size <= start + size
                   for start, size in ranges):
            raise ValueError('batch-2 norm address outside shared VMM')
        return value

    result = []
    for row in rows:
        family, node_id = row['family'], row['node_id']
        args = params[node_id]
        if (tuple(map(len, args)) != ABI_SIZES[family]
                or struct.unpack('<f', args[-1])[0] !=
                struct.unpack('<f', struct.pack('<f', 1e-6))[0]):
            raise ValueError('batch-2 norm ABI or epsilon changed')
        weight_name = _weight_name(family, row['family_ordinal'])
        result.append({
            'node_id': node_id, 'family': family,
            'call_id': row['call_id'], 'weight_name': weight_name,
            'epsilon': 1e-6, 'input_offset': offset(args[0]),
            'output_offset' if family == 'rmsnorm' else 'residual_offset':
                offset(args[2 if family == 'rmsnorm' else 1]),
        })
    if len({row['weight_name'] for row in result}) != 129:
        raise ValueError('duplicate batch-2 norm weight role')
    return {'version': 1, 'graph_index': graph_index,
            'status': 'representative_pointer_offsets_only',
            'target_rank_materialized': False,
            'representative_sha256': graph_sha,
            'recipe_sha256': recipe_sha,
            'layout_sha256': LAYOUT_SHA256, 'calls': result}


if __name__ == '__main__':
    if len(sys.argv) not in (5, 6):
        raise SystemExit('usage: graph.cugraph recipe.json layout.json output.json [graph_index]')
    graph_index = int(sys.argv[5]) if len(sys.argv) == 6 else 62
    paths = [Path(x) for x in sys.argv[1:5]]
    if paths[-1].exists():
        raise ValueError('refuse to overwrite batch-2 norm offsets')
    output = build(*(path.read_bytes() for path in paths[:-1]), graph_index=graph_index)
    paths[-1].parent.mkdir(parents=True, exist_ok=True)
    paths[-1].write_text(json.dumps(output, indent=2) + '\n')
    print(len(output['calls']))
