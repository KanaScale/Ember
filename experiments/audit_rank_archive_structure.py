"""CPU-only rank archive comparison; never rewrites or loads a CUDA graph.

Compare node identities and binary dependency edges, including PDL ports/type.
Equal structure is not proof of interchangeable kernel or resource bindings.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import struct


NODE_TYPES = ('KernelNode', 'MemsetNode', 'MemcpyNode', 'EventRecordNode',
              'EventWaitNode', 'EmptyNode')


def read_dag(path, json_nodes):
    """Read only v2/v3 node IDs/types and dependency records, fail closed.

    Layout: Foundry include/BinaryGraphFormat.h at 8ebf121; v2/v3 share
    64-byte header, 24-byte directory, 168-byte nodes, 12-byte edges.
    Generator records differ and are deliberately not interpreted here.
    """
    data = path.read_bytes()
    if len(data) < 64:
        raise ValueError(f'{path}: truncated header')
    magic, version, flags, nodes, edges, _, sections, _, _, reserved = struct.unpack_from('<8s8I24s', data)
    if magic != b'CUGRAPH\0' or version not in (2, 3) or reserved != bytes(24):
        raise ValueError(f'{path}: unsupported header')
    end = 64 + sections * 24
    if sections != 11 or end > len(data):
        raise ValueError(f'{path}: invalid section directory')
    directory, intervals = {}, []
    for i in range(sections):
        kind, pad, offset, size = struct.unpack_from('<IIQQ', data, 64 + i * 24)
        if kind not in range(11) or kind in directory or pad or offset < end or offset + size > len(data):
            raise ValueError(f'{path}: invalid section range/type')
        directory[kind] = data[offset:offset + size]
        if size:
            intervals.append((offset, offset + size))
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError(f'{path}: overlapping sections')
    if len(directory[1]) != nodes * 168 or len(directory[2]) != edges * 12:
        raise ValueError(f'{path}: inconsistent node/edge counts')
    descriptors = [struct.unpack_from('<IB', directory[1], i * 168) for i in range(nodes)]
    if len({n for n, _ in descriptors}) != nodes or any(t >= len(NODE_TYPES) for _, t in descriptors):
        raise ValueError(f'{path}: duplicate ID or unsupported node type')
    if [(n, NODE_TYPES[t]) for n, t in descriptors] != [(n['id'], n['type']) for n in json_nodes]:
        raise ValueError(f'{path}: binary/JSON node identities differ')
    dependencies = []
    indegree = {n: 0 for n, _ in descriptors}
    successors = {n: [] for n in indegree}
    for source, target, from_port, to_port, edge_type, pad in struct.iter_unpack('<IIBBBB', directory[2]):
        if source not in indegree or target not in indegree or source == target or pad:
            raise ValueError(f'{path}: invalid edge')
        dependencies.append((source, target, from_port, to_port, edge_type))
        indegree[target] += 1
        successors[source].append(target)
    if bool(flags & 2) != bool(dependencies):
        raise ValueError(f'{path}: inconsistent dependency flag')
    ready = deque(n for n, degree in indegree.items() if not degree)
    visited = 0
    while ready:
        n = ready.popleft()
        visited += 1
        for target in successors[n]:
            indegree[target] -= 1
            if not indegree[target]:
                ready.append(target)
    if visited != nodes:
        raise ValueError(f'{path}: cyclic dependencies')
    # Sorting ignores serialization order but preserves duplicate edges.
    dependencies.sort()
    canonical = json.dumps([descriptors, dependencies], separators=(',', ':')).encode()
    return dict(version=version, nodes=nodes, edges=edges,
                structural_sha256=hashlib.sha256(canonical).hexdigest(),
                edge_ports_and_types=dict(Counter(f'{a}/{b}/{t}' for _, _, a, b, t in dependencies)),
                dependencies=dependencies)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def differences(a, b, path=()):
    if type(a) is not type(b):
        yield path, a, b
    elif isinstance(a, dict):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                yield path + (key,), a.get(key), b.get(key)
            else:
                yield from differences(a[key], b[key], path + (key,))
    elif isinstance(a, list):
        if len(a) != len(b):
            yield path + ('length',), len(a), len(b)
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from differences(x, y, path + (str(i),))
    elif a != b:
        yield path, a, b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('output must be new')
    ranks = sorted(args.archive.glob('rank_*'))
    if [r.name for r in ranks] != ['rank_0', 'rank_1', 'rank_2', 'rank_3']:
        p.error('requires the four-rank qualified archive')
    names = sorted(f.name for f in ranks[0].glob('graph_[0-9]*.json'))
    if len(names) != 64 or any(sorted(f.name for f in r.glob('graph_[0-9]*.json')) != names for r in ranks):
        p.error('requires identical 64 graph names per rank')
    result = dict(scope='CPU node/edge structure and byte inventory; not a shared-graph validation',
                  parser_source_commit='8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1',
                  graph_count_per_rank=len(names), inventory=[], comparisons=[], examples={})
    content = {}
    totals = Counter()
    for rank in ranks:
        kinds = Counter()
        for f in sorted(rank.rglob('*')):
            if not f.is_file():
                continue
            kind = 'graph_json' if f.name in names else 'graph_binary' if f.suffix == '.cugraph' else 'packed_binary' if f.suffix == '.img' else 'other'
            size = f.stat().st_size
            sha = digest(f)
            kinds[kind] += size
            totals[kind] += size
            entry = content.setdefault((size, sha), dict(size=size, sha256=sha, paths=[]))
            entry['paths'].append(str(f.relative_to(args.archive)))
        result['inventory'].append(dict(rank=rank.name, bytes_by_kind=dict(kinds), total_bytes=sum(kinds.values())))
    result['total_bytes_by_kind'] = dict(totals)
    result['total_bytes'] = sum(totals.values())
    result['unique_content_bytes'] = sum(v['size'] for v in content.values())
    result['exact_duplicate_bytes'] = result['total_bytes'] - result['unique_content_bytes']
    result['duplicate_files'] = [v for v in content.values() if len(v['paths']) > 1]
    for rank in ranks[1:]:
        counts = Counter()
        by_function = Counter()
        graph_summary = []
        metadata = {}
        for meta in ('region_layout.json', 'decode_graphs.json', 'warmup_state.json'):
            a, b = (json.loads((r / meta).read_text()) for r in (ranks[0], rank))
            metadata[meta] = [('.'.join(path), x, y) for path, x, y in differences(a, b)]
        for name in names:
            a, b = (json.loads((r / name).read_text()) for r in (ranks[0], rank))
            da, db = (read_dag((r / name).with_suffix('.cugraph'), g['nodes'])
                      for r, g in ((ranks[0], a), (rank, b)))
            same_edges = da.pop('dependencies') == db.pop('dependencies')
            desc = lambda g: [(n['id'], n['type'], n.get('params', {}).get('function_name')) for n in g['nodes']]
            node_changes = 0
            if len(a['nodes']) != len(b['nodes']):
                raise ValueError(f'node count mismatch in {rank.name}/{name}')
            for na, nb in zip(a['nodes'], b['nodes']):
                changes = list(differences(na, nb))
                if changes:
                    node_changes += 1
                    function = na.get('params', {}).get('function_name', na['type'])
                    by_function[function] += 1
                for path, x, y in changes:
                    field = '.'.join('*' if item.isdigit() else item for item in path)
                    counts[field] += 1
                    examples = result['examples'].setdefault(field, [])
                    if len(examples) < 3:
                        examples.append(dict(rank=rank.name, graph=name, node=na['id'],
                                             function=na.get('params', {}).get('function_name'),
                                             field='.'.join(path), rank0=x, other=y))
            graph_summary.append(dict(graph=name, nodes=len(a['nodes']), changed_nodes=node_changes,
                node_id_type_name_sequence_equal=desc(a) == desc(b),
                recorded_topology_key_equal=a.get('topology_key') == b.get('topology_key'),
                binary_dependencies_equal=same_edges,
                binary_rank0=da, binary_other=db,
                allocator_events_equal=a.get('allocator_events') == b.get('allocator_events'),
                output_tensors_equal=a.get('output_tensors') == b.get('output_tensors'),
                output_tensor_differences=[('.'.join(path), x, y) for path, x, y in
                    differences(a.get('output_tensors'), b.get('output_tensors'))],
                generators_equal=a.get('generators') == b.get('generators')))
        result['comparisons'].append(dict(rank=rank.name, graphs=graph_summary,
            changed_fields=dict(counts), changed_nodes_by_function=dict(by_function), metadata_differences=metadata))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('graph_count_per_rank','total_bytes','exact_duplicate_bytes','total_bytes_by_kind')}))
    for comparison in result['comparisons']:
        print(json.dumps({k: comparison[k] for k in ('rank','changed_fields','changed_nodes_by_function')}))


if __name__ == '__main__':
    main()
