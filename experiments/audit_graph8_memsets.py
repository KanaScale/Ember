"""Check graph-8 memset geometry and VMM offsets across a saved TP4 set."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from ember.research.representative_graph_source import read_representative_graph

REGION_BASE = 0x600000000000


def audit(archive: Path) -> dict:
    ranks = []
    for rank in range(4):
        root = archive / f'rank_{rank}'
        files = tuple(root.glob('graph_56_FULL_t8_r8_UX_pcN.json'))
        if len(files) != 1:
            raise ValueError(f'missing rank {rank} graph 8')
        graph = json.loads(files[0].read_text())
        structure = read_representative_graph(files[0].with_suffix('.cugraph'),
                                              representative_rank=rank)
        layout_bytes = (root / 'region_layout.json').read_bytes()
        layout = json.loads(layout_bytes)
        rows = []
        for node in graph['nodes']:
            if node['type'] != 'MemsetNode':
                continue
            p = node['params']
            rows.append(dict(node_id=node['id'], offset=p['dst'] - REGION_BASE,
                             element_size=p['elementSize'], width=p['width'],
                             height=p['height'], pitch=p['pitch'], value=p['value']))
        if len(rows) != 64 or len(structure.nodes) != len(graph['nodes']):
            raise ValueError(f'rank {rank} memset coverage changed')
        ranks.append(dict(rank=rank, structural_sha256=structure.structural_sha256,
                          layout_sha256=hashlib.sha256(layout_bytes).hexdigest(),
                          layout_start=layout['start_offset'],
                          layout_end=layout['final_alloc_offset'], rows=rows))
    if any(r['rows'] != ranks[0]['rows'] or
           r['structural_sha256'] != ranks[0]['structural_sha256'] or
           r['layout_sha256'] != ranks[0]['layout_sha256'] for r in ranks[1:]):
        raise ValueError('graph-8 rank structure or memset offsets differ')
    return dict(status='representative_capture_offsets_only',
                current_rank_parameters=False, rank_count=4,
                structural_sha256=ranks[0]['structural_sha256'],
                layout_sha256=ranks[0]['layout_sha256'],
                rows=ranks[0]['rows'])


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), separators=(',', ':')))
