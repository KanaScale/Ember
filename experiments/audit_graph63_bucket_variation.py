"""Summarize node families in the pinned 64-bucket SAVE archive."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys


if __name__ == '__main__':
    root = Path(sys.argv[1])
    rows = []
    for path in sorted(root.glob('graph_*.json')):
        match = re.match(r'graph_(\d+)_.*_t(\d+)_r(\d+)_', path.name)
        if match is None:
            continue
        graph_id, tokens, requests = map(int, match.groups())
        graph = json.loads(path.read_text())
        kinds = Counter(node['type'] for node in graph['nodes'])
        symbols = Counter(node['params'].get('function_name', '')
                          for node in graph['nodes'] if node['type'] == 'KernelNode')
        push = sum(n for name, n in symbols.items()
                   if 'all_reduce_1shot_push_kernel' in name)
        pull = sum(n for name, n in symbols.items()
                   if 'all_reduce_2shot_pull_kernel' in name)
        rows.append({'id': graph_id, 'tokens': tokens, 'requests': requests,
                     'nodes': len(graph['nodes']),
                     'edges': len(graph.get('dependencies', graph.get('edges', []))),
                     'edge_field': ('dependencies' if 'dependencies' in graph
                                    else 'edges' if 'edges' in graph else 'absent'),
                     'kinds': dict(kinds), 'push': push, 'pull': pull})
    assert len(rows) == 64
    result = {'count': len(rows),
              'node_min': min(r['nodes'] for r in rows),
              'node_max': max(r['nodes'] for r in rows),
              'push_min': min(r['push'] for r in rows),
              'push_max': max(r['push'] for r in rows),
              'pull_min': min(r['pull'] for r in rows),
              'pull_max': max(r['pull'] for r in rows),
              'kind_patterns': {','.join(k): n for k, n in
                                Counter(tuple(sorted(r['kinds'])) for r in rows).items()},
              'rows': rows}
    print(json.dumps(result, separators=(',', ':')))
