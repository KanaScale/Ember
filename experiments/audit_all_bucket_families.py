"""CPU-only, address-free inventory of a representative 64-bucket SAVE set.

The JSON is used only to label node families; the v2 files supply topology.
No captured parameter, binary, or rank-local address is exported.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

from ember.research.representative_graph_source import read_representative_graph


def inventory(root: Path) -> dict:
    if root.name != 'rank_0':
        raise ValueError('explicit representative rank_0 directory required')
    files = {}
    for path in root.glob('graph_*.cugraph'):
        match = re.fullmatch(r'graph_(\d+)_FULL_t(\d+)_r(\d+)_UX_pcN\.cugraph', path.name)
        if match is None:
            raise ValueError(f'unexpected representative graph name: {path.name}')
        index, tokens, requests = map(int, match.groups())
        if index in files:
            raise ValueError(f'duplicate bucket {index}')
        files[index] = (path, tokens, requests)
    if set(files) != set(range(64)):
        raise ValueError('incomplete representative 64-bucket archive')
    rows = []
    sequences = {}
    for index in range(64):
        path, tokens, requests = files[index]
        structure = read_representative_graph(path, representative_rank=0)
        source = json.loads(path.with_suffix('.json').read_text())
        raw_nodes = source['nodes']
        if len(raw_nodes) != len(structure.nodes):
            raise ValueError(f'JSON/v2 node count differs at bucket {index}')
        labels = []
        for node, raw in zip(structure.nodes, raw_nodes):
            kind = raw['type']
            if (kind == 'KernelNode') != (node.kind == 0):
                raise ValueError(f'JSON/v2 node kind differs at bucket {index}')
            symbol = raw.get('params', {}).get('function_name', '') if node.kind == 0 else ''
            labels.append((kind, symbol))
        sequences[index] = labels
        collective = Counter(symbol for kind, symbol in labels if kind == 'KernelNode'
                             and ('all_reduce' in symbol or 'allreduce' in symbol.lower()))
        rows.append(dict(index=index, batch=tokens, requests=requests,
                         nodes=len(structure.nodes), edges=len(structure.edges),
                         kinds=dict(Counter(kind for kind, _ in labels)),
                         collectives=dict(collective),
                         structural_sha256=structure.structural_sha256))
    baseline = sequences[63]
    for row in rows:
        matcher = SequenceMatcher(None, baseline, sequences[row['index']], autojunk=False)
        differences = [dict(op=op, base=[i, j], target=[a, b])
                       for op, i, j, a, b in matcher.get_opcodes() if op != 'equal']
        row['vs_batch_1'] = differences
        row['added_labels'] = dict(Counter(
            label for change in differences if change['op'] in ('insert', 'replace')
            for label in sequences[row['index']][slice(*change['target'])]
            for label in ('|'.join(label),)))
        row['removed_labels'] = dict(Counter(
            label for change in differences if change['op'] in ('delete', 'replace')
            for label in baseline[slice(*change['base'])]
            for label in ('|'.join(label),)))
    return dict(count=len(rows), representative_rank=0, rows=rows)


if __name__ == '__main__':
    print(json.dumps(inventory(Path(sys.argv[1])), separators=(',', ':')))
