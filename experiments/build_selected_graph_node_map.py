"""Strict, address-free representative SAVE node-to-call map for one bucket.

The inputs must be from one capture. This never binds target-rank parameters.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from ember.research.representative_graph_source import read_representative_graph


def _family(node: dict) -> str:
    kind = node['type']
    if kind == 'EventRecordNode':
        return 'event'
    if kind == 'MemsetNode':
        return 'memset'
    if kind != 'KernelNode':
        raise ValueError(f'unqualified node type {kind}')
    symbol = node['params']['function_name']
    # The first batch-64 attention call materializes its ALiBi slopes while
    # capture is active. Keep these setup kernels distinct from the attention
    # execution kernel; the current-rank graph producer must supply them too.
    if 'arange_cuda_out' in symbol:
        return 'attention_setup_arange'
    if 'FillFunctor' in symbol:
        return 'attention_setup_fill'
    if 'pow_tensor_tensor_kernel' in symbol:
        return 'attention_setup_pow'
    for fragment, family in (
        ('all_reduce_1shot_push_kernel', 'push'),
        ('all_reduce_2shot_pull_kernel', 'pull'),
        ('FusedAddRMSNormKernel', 'fused_rmsnorm'),
        ('RMSNormKernel', 'rmsnorm'),
        ('BatchPrefillWithPagedKVCacheKernel', 'attention'),
        ('PersistentVariableLengthMergeStatesKernel', 'merge'),
    ):
        if fragment in symbol:
            return family
    return {
        '_vocab_parallel_embedding_kernel': 'embedding',
        '_all_gather_kernel_inner': 'all_gather',
        'softcap_inplace_logits_kernel': 'softcap',
    }.get(symbol, 'operator')


def build(root: Path, graph_index: int, expected_structure: str) -> dict:
    if type(graph_index) is not int or graph_index not in range(64):
        raise ValueError('invalid graph index')
    candidates = tuple(root.glob(f'graph_{graph_index}_*.cugraph'))
    if root.name != 'rank_0' or len(candidates) != 1:
        raise ValueError('one explicit representative rank-0 graph required')
    path = candidates[0]
    structure = read_representative_graph(path, representative_rank=0)
    if structure.structural_sha256 != expected_structure:
        raise ValueError('live graph structure differs from qualified 64-bucket set')
    graph = json.loads(path.with_suffix('.json').read_text())
    operator = json.loads((root / f'ember-gemm-calls-{graph_index}.json').read_text())
    scopes = json.loads((root / f'ember-missing-calls-{graph_index}.json').read_text())
    nodes = graph['nodes']
    if (len(nodes) != len(structure.nodes)
            or [n['id'] for n in nodes] != list(range(len(nodes)))
            or operator.get('capture_index') != graph_index
            or scopes.get('capture_index') != graph_index
            or operator.get('graph_nodes') != len(nodes)
            or scopes.get('graph_nodes') != len(nodes)
            or operator.get('full_capture_used') is not True
            or scopes.get('full_capture_used') is not True):
        raise ValueError('mixed or incomplete representative capture inputs')
    mapping = {}
    for ordinal, call in enumerate(operator['calls']):
        owned = call.get('nodes')
        if not isinstance(owned, list) or not owned or len(owned) != len(set(owned)):
            raise ValueError('invalid operator call ownership')
        for node_id in owned:
            if (type(node_id) is not int or node_id not in range(len(nodes))
                    or node_id in mapping or nodes[node_id]['type'] == 'EventRecordNode'):
                raise ValueError('overlapping or invalid operator node')
            mapping[node_id] = dict(node_id=node_id,
                                    family='memset' if nodes[node_id]['type'] == 'MemsetNode' else 'operator',
                                    source='torch_dispatch', call_id=ordinal,
                                    kind=nodes[node_id]['type'])
    allowed = {
        'norm': {'rmsnorm', 'fused_rmsnorm'},
        'attention': {'attention', 'merge', 'attention_setup_arange',
                      'attention_setup_fill', 'attention_setup_pow'},
        'push': {'push', 'pull'},
        'embedding': {'embedding'},
        'all_gather': {'all_gather'},
        'softcap': {'softcap'},
    }
    for ordinal, call in enumerate(scopes['calls']):
        scope = call.get('scope')
        raw_nodes = call.get('nodes')
        if (scope not in allowed or not isinstance(raw_nodes, list)
                or any(type(node_id) is not int or node_id not in range(len(nodes))
                       for node_id in raw_nodes)
                or len(raw_nodes) != len(set(raw_nodes))):
            raise ValueError('unknown representative call scope')
        owned = [node_id for node_id in raw_nodes
                 if node_id not in mapping and _family(nodes[node_id]) in allowed[scope]]
        counts = Counter(_family(nodes[node_id]) for node_id in owned)
        attention_counts = {'attention': 1, 'merge': 1}
        if (scope == 'attention' and graph_index == 0
                and call.get('metadata', {}).get('layer_id') == 0):
            attention_counts.update(attention_setup_arange=1,
                                    attention_setup_fill=1,
                                    attention_setup_pow=1)
        if owned and ((scope == 'attention' and counts != attention_counts)
                      or (scope != 'attention' and len(owned) != 1)):
            raise ValueError(f'ambiguous {scope} scope at call {ordinal}: {counts}')
        for node_id in owned:
            if node_id in mapping:
                raise ValueError('overlapping current call ownership')
            mapping[node_id] = dict(node_id=node_id, family=_family(nodes[node_id]),
                                    source=scope, call_id=ordinal,
                                    kind=nodes[node_id]['type'])
    for node in nodes:
        if node['type'] == 'EventRecordNode' and node['id'] not in mapping:
            mapping[node['id']] = dict(node_id=node['id'], family='event',
                                       source='graph_event', call_id=None,
                                       kind=node['type'])
    if set(mapping) != set(range(len(nodes))):
        absent = sorted(set(range(len(nodes))) - set(mapping))
        families = Counter(_family(nodes[index]) for index in absent)
        raise ValueError(f'unmapped nodes {absent[:12]}, families {families}')
    rows = [mapping[index] for index in range(len(nodes))]
    return dict(version=1, graph_index=graph_index, batch_size=64-graph_index,
                status='representative_call_map_only',
                target_rank_current_parameters=False,
                structural_sha256=structure.structural_sha256,
                representative_v2_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                counts=dict(Counter(row['family'] for row in rows)), calls=rows)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    index = int(sys.argv[2])
    output = Path(sys.argv[3])
    baseline = json.loads(Path(sys.argv[4]).read_text())
    expected = next(row['structural_sha256'] for row in baseline['rows']
                    if row['index'] == index)
    result = build(root, index, expected)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(index, result['batch_size'], len(result['calls']), result['counts'])
