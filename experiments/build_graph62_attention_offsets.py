"""Extract batch-2 attention activation offsets from representative observations.

Only offsets and view geometry are emitted; no captured pointer or plan bytes
are inputs to a target rank's parameter binding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from ember.research.graph63_activation_layout import LAYOUT_SHA256
from experiments.build_graph63_activation_views import _pointer, _view


GRAPH_JSON_SHA256 = '3f97decadec48806eb6669b163b522609c8c5124e3fca55c4a056bf45c572cc2'
TRACE_SHA256 = 'baa98e67b6742305b006934f330d5a660937afa4de4e2caf7cd0a231aeeb0025'
RECIPE_SHA256 = 'a48a13d755a05813c3727df0de097d11ea46de76746c059c2f5fded6cc8aa4f8'
GRAPH56_JSON_SHA256 = '09d8764df2afd5ce1e931f9927027279a032dea19eebbc61b8510f3e714640ca'
GRAPH56_TRACE_SHA256 = 'd25b1faf8b2b4bc6c68d60ed109a6643f858f9ecb2753f4f7a000620cede180e'
GRAPH56_RECIPE_SHA256 = 'e0a40e69eee30647e15c989afbc6e30b6eeca942bfd549a3e106942dc3691174'


def build(graph_bytes: bytes, trace_bytes: bytes, recipe_bytes: bytes,
          layout_bytes: bytes, *, graph_index: int = 62) -> dict:
    sources = (graph_bytes, trace_bytes, recipe_bytes, layout_bytes)
    expected = ((GRAPH_JSON_SHA256, TRACE_SHA256, RECIPE_SHA256, LAYOUT_SHA256)
                if graph_index == 62 else
                (GRAPH56_JSON_SHA256, GRAPH56_TRACE_SHA256,
                 GRAPH56_RECIPE_SHA256, LAYOUT_SHA256) if graph_index == 56
                else None)
    if expected is None:
        raise ValueError('unsupported attention offset graph')
    if tuple(hashlib.sha256(x).hexdigest() for x in sources) != expected:
        raise ValueError('batch-2 representative source identity changed')
    graph, trace, recipe, layout = map(json.loads, sources)
    batch_size = 2 if graph_index == 62 else 8
    node_count = 1159 if graph_index == 62 else 1223
    if (trace.get('capture_index') != graph_index or trace.get('graph_nodes') != node_count
            or recipe.get('graph_index') != graph_index or len(graph['nodes']) != node_count
            or layout.get('capture_loop_version') != 2):
        raise ValueError('batch-2 source shape or layout changed')
    ranges = [tuple(x) for x in layout['live_ranges']]
    by_call = {}
    for row in recipe['calls']:
        if row['family'] in ('attention', 'merge'):
            by_call.setdefault(row['call_id'], {})[row['family']] = row
    if len(by_call) != 64 or any(set(pair) != {'attention', 'merge'}
                                 for pair in by_call.values()):
        raise ValueError('incomplete batch-2 attention/merge pairing')
    rows = []
    for call_id, pair in by_call.items():
        call = trace['calls'][call_id]
        attention, merge = pair['attention'], pair['merge']
        layer = attention['call_metadata']['layer_id']
        if (call['scope'] != 'attention' or call['metadata']['layer_id'] != layer
                or merge['call_metadata']['layer_id'] != layer
                or set(call['nodes']) != {attention['node_id'], merge['node_id']}
                and not {attention['node_id'], merge['node_id']} <= set(call['nodes'])):
            raise ValueError('batch-2 attention call ownership changed')
        q = call['inputs'][0]
        out = call['outputs']
        if (q['shape'] != [batch_size, 2048] or q['stride'] != [2560, 1]
                or out['shape'] != [batch_size, 2048]
                or out['stride'] != [2048, 1]):
            raise ValueError('batch-2 attention activation geometry changed')
        source_q_view, out_view = _view(q, ranges), _view(out, ranges)
        a_slots = graph['nodes'][attention['node_id']]['params']['kernelParams']
        m_slots = graph['nodes'][merge['node_id']]['params']['kernelParams']
        if len(a_slots) != 1 or a_slots[0]['size'] != 384:
            raise ValueError('representative attention ABI changed')
        packed_q = _pointer(a_slots[0])
        packed_q_view = _view({**q, 'shape': [batch_size, 2048],
                               'stride': [2048, 1],
                               'address_observation_only': packed_q}, ranges)
        # Batch 2 inserts a direct copy before each attention kernel. Its
        # destination is the contiguous Q read by FlashInfer, whereas the
        # Framework call observes the original strided Q tensor.
        copy_node = graph['nodes'][attention['node_id'] - 1]['params']
        copy_args = copy_node.get('kernelParams', ())
        if (not isinstance(copy_node.get('function_name'), str)
                or 'direct_copy_kernel_cuda' not in copy_node['function_name']
                or len(copy_args) != 2 or copy_args[1]['size'] != 536
                or any(address.to_bytes(8, 'little').hex()
                       not in copy_args[1]['value_hex']
                       for address in (q['address_observation_only'], packed_q))
                or _pointer(m_slots[3]) != out['address_observation_only']):
            raise ValueError('representative attention pointer roles changed')
        rows.append({'layer_id': layer, 'node_id': attention['node_id'],
                     'merge_node_id': merge['node_id'],
                     'source_query_offset': source_q_view['offset'],
                     'query_offset': packed_q_view['offset'],
                     'query_span_bytes': packed_q_view['span_bytes'],
                     'output_offset': out_view['offset'],
                     'output_span_bytes': out_view['span_bytes']})
    rows.sort(key=lambda x: x['layer_id'])
    if [row['layer_id'] for row in rows] != list(range(64)):
        raise ValueError('missing or duplicate batch-2 attention layer')
    return {'version': 1, 'graph_index': graph_index, 'batch_size': batch_size,
            'status': 'representative_offsets_only',
            'target_rank_materialized': False,
            'source_sha256': dict(zip(('graph_json', 'trace', 'recipe', 'layout'), expected)),
            'calls': rows}


if __name__ == '__main__':
    if len(sys.argv) not in (6, 7):
        raise SystemExit('usage: graph.json trace.json recipe.json layout.json output.json [graph_index]')
    graph_index = int(sys.argv[6]) if len(sys.argv) == 7 else 62
    paths = [Path(value) for value in sys.argv[1:6]]
    if paths[-1].exists():
        raise ValueError('refuse to overwrite batch-2 offset artifact')
    result = build(*(path.read_bytes() for path in paths[:-1]), graph_index=graph_index)
    paths[-1].parent.mkdir(parents=True, exist_ok=True)
    paths[-1].write_text(json.dumps(result, indent=2) + '\n')
    print(len(result['calls']))
