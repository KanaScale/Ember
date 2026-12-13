"""Export capture-observed, address-free supplemental sources for a push graph.

The operator trace supplies its own current-rank lowering recipe. This file
describes the remaining nodes only; it is never a target-rank binding.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from ember.research.graph63_missing_calls import SOURCES, parameter_slots


def _slots(node: dict, family: str) -> list[dict]:
    if family.startswith('attention_setup_'):
        return [dict(index=i, bytes=p['size'], source='current_flashinfer_alibi_initialization', binding='current_call_required') for i,p in enumerate(node['params']['kernelParams'])]
    if family == 'pull':
        if tuple(p['size'] for p in node['params']['kernelParams']) != (104,):
            raise ValueError('unqualified two-shot pull ABI')
        return [dict(index=0, bytes=104,
                     source='current_communicator_registered_input_table',
                     binding='current_pull_provider_required')]
    if family != 'all_gather':
        return parameter_slots(node, family)
    # The batch-2/8 gather specialization has one additional int32 ABI slot
    # compared with graph 63. It still needs current-compiler decoding.
    sizes = tuple(p['size'] for p in node['params']['kernelParams'])
    if sizes not in ((8, 8, 8, 4, 4, 8, 8), (8, 8, 8, 4, 8, 8)):
        raise ValueError(f'unqualified selected all-gather ABI: {sizes}')
    hints = {0: 'call.local_input', 1: 'symmetric_workspace.multicast',
             2: 'symmetric_workspace.signals'}
    return [{'index': i, 'bytes': size,
             'source': hints.get(i, f'current_all_gather_call_and_provider.abi_slot_{i}'),
             'binding': 'abi_decoder_required'}
            for i, size in enumerate(sizes)]


def build(graph: dict, scopes: dict, node_map: dict, *, index: int) -> dict:
    if index not in range(64):
        raise ValueError('only observed batch-2/8 push graphs are qualified')
    nodes = graph['nodes']
    rows = node_map['calls']
    if (node_map.get('graph_index') != index
            or node_map.get('batch_size') != 64 - index
            or scopes.get('capture_index') != index
            or len(nodes) != len(rows)
            or scopes.get('graph_nodes') != len(nodes)
            or [row['node_id'] for row in rows] != list(range(len(nodes)))
            or node_map.get('status') != 'representative_call_map_only'):
        raise ValueError('mixed or incomplete selected graph evidence')
    expected = Counter({'event': 1, 'embedding': 1, 'push': 129,
                        'rmsnorm': 1, 'fused_rmsnorm': 128,
                        'attention': 64, 'merge': 64,
                        'all_gather': 1, 'softcap': 1})
    if index <= 25:
        del expected['push']
        expected['pull'] = 129
    if index == 0:
        expected.update({f'attention_setup_{k}': 1 for k in ('arange', 'fill', 'pow')})
    supplemental = []
    ordinals = Counter()
    for row in rows:
        family = row['family']
        if row['source'] == 'torch_dispatch':
            if family not in ('operator', 'memset'):
                raise ValueError('operator trace owns a supplemental family')
            continue
        if family not in expected:
            raise ValueError(f'unsupported supplemental family: {family}')
        call_id = row['call_id']
        scope = row['source']
        if family == 'event':
            if scope != 'graph_event' or call_id is not None:
                raise ValueError('event must belong to the graph')
            metadata = {}
            scope = 'graph'
        else:
            if (type(call_id) is not int
                    or not 0 <= call_id < len(scopes['calls'])
                    or scopes['calls'][call_id]['scope'] != scope
                    or row['node_id'] not in scopes['calls'][call_id]['nodes']):
                raise ValueError('supplemental call ownership changed')
            raw = scopes['calls'][call_id].get('metadata', {})
            # Only the semantic layer ID crosses into the recipe. Captured
            # addresses and FlashInfer plan bytes are observations, not inputs.
            metadata = ({'layer_id': raw['layer_id']}
                        if family in ('attention', 'merge') else {})
            if metadata and (type(metadata['layer_id']) is not int
                             or metadata['layer_id'] not in range(64)):
                raise ValueError('invalid attention layer source')
        supplemental.append({
            'node_id': row['node_id'], 'family': family,
            'call_id': call_id, 'call_scope': scope,
            'call_metadata': metadata,
            'family_ordinal': ordinals[family],
            'parameter_slots': _slots(nodes[row['node_id']], family),
            'current_sources': (['current_activation', 'current_peer_input_table',
                                 'current_semaphores_and_pull_workspace']
                                if family == 'pull' else ['current_flashinfer_alibi_owner'] if family.startswith('attention_setup_') else list(SOURCES[family])),
            'status': 'semantic_source_recipe_only',
        })
        ordinals[family] += 1
    if Counter(ordinals) != expected:
        raise ValueError(f'incomplete supplemental graph sources: {ordinals}')
    return {
        'version': 1, 'graph_index': index,
        'status': 'representative_semantic_recipes',
        'full_capture_used_on_representative': True,
        'target_rank_current_params_available': False,
        'node_map_sha256': hashlib.sha256(json.dumps(
            node_map, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'calls': supplemental,
    }


if __name__ == '__main__':
    graph_path, scopes_path, map_path, output_path, index = sys.argv[1:]
    graph = json.loads(Path(graph_path).read_text())
    scopes = json.loads(Path(scopes_path).read_text())
    node_map = json.loads(Path(map_path).read_text())
    result = build(graph, scopes, node_map, index=int(index))
    Path(output_path).write_text(json.dumps(result, indent=2) + '\n')
    print(index, len(result['calls']))
