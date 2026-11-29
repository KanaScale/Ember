"""CPU audit for the qualified vLLM Foundry filename-based graph selection.

Duplicate runtime identifiers are ambiguous: the qualified loader keeps the
last entry and does not finish the shadowed entries' allocator events. Absence
of duplicates alone does not prove a second SAVE pass or memory compatibility.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tomllib


NAME = re.compile(r'graph_(\d+)_([A-Z_]+)_t(\d+)_r(\d+|N)_([UX])([LX])_pc(\d+|N)\.json$')


def audit_rank(root: Path) -> dict:
    rows, groups = [], defaultdict(list)
    for path in root.glob('graph_*.json'):
        match = NAME.fullmatch(path.name)
        if match is None:
            continue
        data = path.read_bytes()
        graph = json.loads(data)
        events = graph['allocator_events']['events']
        row = dict(file=path.name, capture_index=int(match[1]),
                   identifier=list(match.groups()[1:]), sha256=hashlib.sha256(data).hexdigest(),
                   start_base_addr=graph['allocator_events']['start_base_addr'],
                   allocator_events=events, node_types=dict(Counter(n['type'] for n in graph['nodes'])),
                   output_tensors=graph['output_tensors'])
        rows.append(row)
    rows.sort(key=lambda row: row['capture_index'])
    if not rows or len({r['capture_index'] for r in rows}) != len(rows):
        raise ValueError('missing graphs or ambiguous capture indices')
    for row in rows:
        groups[tuple(row['identifier'])].append(row)
    duplicates = [dict(identifier=list(key), files=[r['file'] for r in entries],
                       selected_file=entries[-1]['file'],
                       shadowed_alloc_bytes=sum(e['size'] for r in entries[:-1]
                                                for e in r['allocator_events'] if e['type'] == 'alloc'))
                  for key, entries in groups.items() if len(entries) > 1]
    return dict(rank_directory=str(root), graphs=rows, duplicate_identifiers=duplicates,
                unambiguous=not duplicates,
                scope='filename selection audit; not proof of SAVE pass 2 or address parity')


def check_load_config(config: Path) -> list[dict]:
    data = tomllib.loads(config.read_text())
    if data.get('mode') != 'load':
        raise ValueError('LOAD probe requires a load config')
    root = Path(data['workspace_root'])
    ranks = sorted(root.glob('rank_*'))
    if not (root / 'warmup_state.json').is_file() or not ranks:
        raise ValueError('missing warmup state or rank archives')
    reports = [audit_rank(rank) for rank in ranks if rank.is_dir()]
    if not reports or any(not r['unambiguous'] for r in reports):
        raise ValueError('ambiguous vLLM graph identifiers: retain pass-1 evidence and create '
                         'a clean SAVE-pass-2 archive using its warmup state before LOAD')
    return reports


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rank_directory', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('output must be new')
    report = audit_rank(a.rank_directory)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'unambiguous': report['unambiguous'],
                      'duplicates': report['duplicate_identifiers']}))
