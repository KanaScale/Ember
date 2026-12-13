"""Extract batch-2 tail and push activation roles, never target-rank addresses."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

from ember.research.graph63_activation_layout import LAYOUT_SHA256
from experiments.graph63_representative_norm_source import _arguments
from experiments.graph63_representative_tail_source import _offset

GRAPH_SHA256 = '4b9ada287475f0e3d7ff0963a2443615c2989f4d5abb1f2a64f3fb8e60985e0c'
RECIPE_SHA256 = 'a48a13d755a05813c3727df0de097d11ea46de76746c059c2f5fded6cc8aa4f8'
GRAPH56_SHA256 = 'da14b525e9ea6fe416d7ce4546f5461b6a86cf455ac1c0cd457767527405eed5'
RECIPE56_SHA256 = 'e0a40e69eee30647e15c989afbc6e30b6eeca942bfd549a3e106942dc3691174'


def build(graph_bytes: bytes, recipe_bytes: bytes, layout_bytes: bytes,
          *, graph_index: int = 62) -> dict:
    if graph_index not in (62, 56):
        raise ValueError('unsupported tail offset graph')
    graph_sha = GRAPH_SHA256 if graph_index == 62 else GRAPH56_SHA256
    recipe_sha = RECIPE_SHA256 if graph_index == 62 else RECIPE56_SHA256
    batch_size = 2 if graph_index == 62 else 8
    if tuple(hashlib.sha256(x).hexdigest() for x in
             (graph_bytes, recipe_bytes, layout_bytes)) != (
             graph_sha, recipe_sha, LAYOUT_SHA256):
        raise ValueError('unqualified batch-2 tail source')
    recipe = json.loads(recipe_bytes)
    ranges = json.loads(layout_bytes)['live_ranges']
    selected = [r for r in recipe['calls'] if r['family'] in
                ('embedding', 'push', 'all_gather', 'softcap')]
    if (recipe.get('graph_index') != graph_index or
            Counter(r['family'] for r in selected) !=
            Counter({'embedding': 1, 'push': 129,
                     'all_gather': 1, 'softcap': 1})):
        raise ValueError('incomplete batch-2 tail roles')
    args = _arguments(graph_bytes, {r['node_id'] for r in selected})
    rows = []
    for row in selected:
        family, node_id = row['family'], row['node_id']
        params = args[node_id]
        item = {'node_id': node_id, 'family': family,
                'call_id': row['call_id'],
                'family_ordinal': row['family_ordinal']}
        if family == 'push':
            if len(params) != 1 or len(params[0]) != 80:
                raise ValueError('batch-2 push ABI changed')
            nvec, rank = struct.unpack_from('<II', params[0], 16)
            if (nvec, rank) != (640 * batch_size, 0):
                raise ValueError('batch-2 push shape/rank changed')
            item['input_offset'] = _offset(params[0][:8], ranges, 10240 * batch_size)
            item['output_offset'] = _offset(params[0][8:16], ranges, 10240 * batch_size)
            if item['input_offset'] == item['output_offset']:
                raise ValueError('batch-2 push activation alias')
        elif family == 'embedding':
            if tuple(map(len, params)) != (8,) * 5:
                raise ValueError('batch-2 embedding ABI changed')
            item['output_offset'] = _offset(params[2], ranges, 10240 * batch_size)
        elif family == 'all_gather':
            if tuple(map(len, params)) != (8, 8, 8, 4, 4, 8, 8):
                raise ValueError('batch-2 all-gather ABI changed')
            item['input_offset'] = _offset(params[0], ranges, 75968 * batch_size)
        else:
            if (tuple(map(len, params)) != (8, 4, 4, 8, 4, 8, 8)
                    or tuple(struct.unpack('<I', params[i])[0]
                             for i in (1, 2, 4)) != (151936 * batch_size,) * 3):
                raise ValueError('batch-2 softcap ABI changed')
            item['input_role'] = 'current_all_gather_output'
            item['output_offset'] = _offset(params[3], ranges, 607744 * batch_size)
        rows.append(item)
    rows.sort(key=lambda r: r['node_id'])
    if len(rows) != 132 or len({r['node_id'] for r in rows}) != 132:
        raise ValueError('duplicate batch-2 tail node')
    return {'version': 1, 'graph_index': graph_index,
            'status': 'representative_pointer_offsets_only',
            'target_rank_materialized': False,
            'representative_sha256': graph_sha,
            'recipe_sha256': recipe_sha,
            'layout_sha256': LAYOUT_SHA256, 'calls': rows}


if __name__ == '__main__':
    if len(sys.argv) not in (5, 6):
        raise SystemExit('usage: graph.cugraph recipe.json layout.json output.json [graph_index]')
    graph_index = int(sys.argv[5]) if len(sys.argv) == 6 else 62
    paths = [Path(x) for x in sys.argv[1:5]]
    if paths[-1].exists():
        raise ValueError('refuse to overwrite batch-2 tail offsets')
    output = build(*(path.read_bytes() for path in paths[:-1]), graph_index=graph_index)
    paths[-1].parent.mkdir(parents=True, exist_ok=True)
    paths[-1].write_text(json.dumps(output, indent=2) + '\n')
    print(Counter(row['family'] for row in output['calls']))
