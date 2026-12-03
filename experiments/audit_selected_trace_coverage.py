"""Report exact observed ownership and gaps in a selected representative SAVE."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from ember.representative_graph_source import read_representative_graph


def audit(root: Path, baseline: dict, indices: tuple[int, ...]) -> dict:
    rows = []
    for index in indices:
        candidates = tuple(root.glob(f'graph_{index}_*.cugraph'))
        if root.name != 'rank_0' or len(candidates) != 1:
            raise ValueError(f'missing representative graph {index}')
        path = candidates[0]
        structure = read_representative_graph(path, representative_rank=0)
        prior = next(row for row in baseline['rows'] if row['index'] == index)
        graph = json.loads(path.with_suffix('.json').read_text())
        operator_path = root / f'ember-gemm-calls-{index}.json'
        scope_path = root / f'ember-missing-calls-{index}.json'
        operator = json.loads(operator_path.read_text())
        scope = json.loads(scope_path.read_text())
        nodes = graph['nodes']
        if (len(nodes) != len(structure.nodes)
                or prior['structural_sha256'] != structure.structural_sha256
                or operator.get('capture_index') != index
                or scope.get('capture_index') != index
                or operator.get('graph_nodes') != len(nodes)
                or scope.get('graph_nodes') != len(nodes)):
            raise ValueError(f'mixed or changed graph {index}')
        op_ids = [node for call in operator['calls'] for node in call['nodes']]
        scope_ids = [node for call in scope['calls'] for node in call['nodes']]
        if (len(op_ids) != len(set(op_ids))
                or any(type(node) is not int or node not in range(len(nodes))
                       for node in op_ids + scope_ids)):
            raise ValueError(f'invalid trace node identity at graph {index}')
        observed = set(op_ids) | set(scope_ids)
        missing = [nodes[i] for i in range(len(nodes)) if i not in observed]
        rows.append(dict(index=index, batch_size=64-index,
                         nodes=len(nodes), structural_sha256=structure.structural_sha256,
                         operator_owned=len(op_ids), scoped_unique=len(set(scope_ids)),
                         overlap=len(set(op_ids) & set(scope_ids)),
                         unobserved=len(missing),
                         unobserved_symbols=dict(Counter(
                             node['params'].get('function_name', node['type'])
                             for node in missing)),
                         operator_trace_sha256=hashlib.sha256(operator_path.read_bytes()).hexdigest(),
                         scope_trace_sha256=hashlib.sha256(scope_path.read_bytes()).hexdigest()))
    return dict(status='representative_trace_coverage_only',
                current_rank_parameters=False, rows=rows)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    baseline = json.loads(Path(sys.argv[2]).read_text())
    result = audit(root, baseline, tuple(map(int, sys.argv[3:])))
    print(json.dumps(result, indent=2))
