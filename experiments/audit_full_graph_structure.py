"""CPU-only audit of complete Foundry v2 binary topology across TP4 ranks.

The JSON for a template member can omit dependencies. Use the binary section
as the structural oracle; this tool does not build a deployable graph.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from ember.research.foundry_template_archive import binary_slots


def sha(data):
    return hashlib.sha256(data).hexdigest()


def graph_record(binary_path):
    binary_path = Path(binary_path)
    raw = binary_path.read_bytes()
    binary_slots(raw)
    magic, version, flags, nodes, edges, generators, sections, strings, missing_attrs, _ = (
        struct.unpack_from('<8s8I24s', raw))
    if magic != b'CUGRAPH\0' or version != 2 or missing_attrs:
        raise ValueError('requires qualified complete v2 graph attributes')
    offsets = {}
    for kind in range(11):
        actual, pad, offset, size = struct.unpack_from('<IIQQ', raw, 64 + kind * 24)
        if actual != kind or pad or offset + size > len(raw):
            raise ValueError('invalid section directory')
        offsets[kind] = raw[offset:offset+size]
    graph_path = binary_path.with_suffix('.json')
    graph = json.loads(graph_path.read_bytes())
    if len(graph['nodes']) != nodes:
        raise ValueError('JSON/binary node count differs')
    json_edges = len(graph.get('dependencies', []))
    if json_edges not in (0, edges):
        raise ValueError('JSON dependencies incomplete')
    if edges and not offsets[2]:
        raise ValueError('missing binary dependencies')
    return dict(graph=binary_path.name, nodes=nodes, binary_edges=edges,
                json_edges=json_edges, json_omits_edges=bool(edges and not json_edges),
                edge_sha256=sha(offsets[2]), node_table_sha256=sha(offsets[1]),
                allocator_sha256=sha(offsets[8]), output_sha256=sha(offsets[9]),
                generators_sha256=sha(offsets[7]),
                binary_sha256=sha(raw), json_sha256=sha(graph_path.read_bytes()))


def audit(root):
    root = Path(root)
    ranks = []
    for rank in range(4):
        paths = sorted((root/f'rank_{rank}').glob('graph_[0-9]*.cugraph'))
        if not paths:
            raise ValueError(f'no graphs at rank {rank}')
        records = {p.name: graph_record(p) for p in paths}
        ranks.append(records)
    names = set(ranks[0])
    if any(set(rank) != names for rank in ranks):
        raise ValueError('rank graph set mismatch')
    mismatched = []
    for name in sorted(names):
        values = [rank[name] for rank in ranks]
        if len({(v['nodes'], v['binary_edges'], v['edge_sha256']) for v in values}) != 1:
            mismatched.append(name)
    if mismatched:
        raise ValueError(f'cross-rank binary DAG mismatch: {mismatched[:5]}')
    return dict(format_version=1, source=str(root), rank_count=4,
                graph_count=len(names), json_member_omissions=[
                    sum(v['json_omits_edges'] for v in rank.values()) for rank in ranks],
                total_binary_edges=[sum(v['binary_edges'] for v in rank.values()) for rank in ranks],
                source_role='capture oracle only; not a deployable template',
                graphs=[dict(graph=name, ranks=[rank[name] for rank in ranks]) for name in sorted(names)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.archive), indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(result)
    else:
        print(result, end='')
