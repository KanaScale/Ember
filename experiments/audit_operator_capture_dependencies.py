"""Read-only CPU inventory of the qualified capture oracle, never a producer.

Run against an existing operator-call SAVE archive. No torch/CUDA imports or
model execution. Exact node/call coverage is diagnostic, not a binding claim.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit_graph(graph, trace):
    nodes = graph['nodes']
    ids = [node['id'] for node in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate graph node identity')
    covered = set()
    operators = Counter()
    for call in trace['calls']:
        for index in call['nodes']:
            if type(index) is not int or not 0 <= index < len(nodes) or index in covered:
                raise ValueError('invalid or overlapping call node membership')
            covered.add(index)
        operators[call['call']['operator']] += len(call['nodes'])
    uncovered = Counter()
    node_types = Counter()
    binaries = defaultdict(set)
    missing_binary_identity = 0
    for index, node in enumerate(nodes):
        node_types[node['type']] += 1
        if node['type'] == 'KernelNode':
            params = node.get('params', {})
            binary = params.get('kernel_source_binary_hash')
            if type(binary) is int and 0 <= binary < 2**64:
                binaries[params.get('function_name', '<missing-symbol>')].add(binary)
            else:
                missing_binary_identity += 1
        if index not in covered:
            uncovered[node.get('params', {}).get('function_name', node['type'])] += 1
    return dict(nodes=len(nodes), covered_nodes=len(covered), uncovered_nodes=len(nodes)-len(covered),
                node_types=dict(node_types), covered_by_operator=dict(operators),
                uncovered_by_function=dict(uncovered),
                kernel_binary_identities={key: sorted(values) for key, values in sorted(binaries.items())},
                missing_kernel_binary_identity=missing_binary_identity,
                graph_metadata_keys=sorted(set(graph)-{'nodes'}))


def audit(root):
    root = Path(root)
    ranks = []
    for rank in range(4):
        directory = root / f'rank_{rank}'
        traces = sorted(directory.glob('ember-gemm-calls-*.json'))
        if not traces:
            raise ValueError(f'no call traces for rank {rank}')
        graphs = []
        seen = set()
        for trace_path in traces:
            trace_raw = trace_path.read_bytes()
            trace = json.loads(trace_raw)
            index = trace['capture_index']
            if type(index) is not int or index < 0 or index in seen:
                raise ValueError('invalid/duplicate capture index')
            seen.add(index)
            candidates = list(directory.glob(f'graph_{index}_*.json'))
            if len(candidates) != 1:
                raise ValueError(f'ambiguous graph for trace {trace_path}')
            path, = candidates
            raw = path.read_bytes()
            graphs.append(dict(name=path.name, capture_index=index,
                               graph_sha256=digest(raw), trace_sha256=digest(trace_raw),
                               **audit_graph(json.loads(raw), trace)))
        auxiliary = []
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.name.startswith(('graph_', 'ember-gemm-calls-')):
                continue
            auxiliary.append(dict(name=path.name, bytes=path.stat().st_size,
                                  sha256=digest(path.read_bytes()),
                                  source='capture_oracle_only_not_approved_for_new_binding'))
        ranks.append(dict(rank=rank, graph_count=len(graphs),
                          nodes=sum(g['nodes'] for g in graphs),
                          covered_nodes=sum(g['covered_nodes'] for g in graphs),
                          uncovered_nodes=sum(g['uncovered_nodes'] for g in graphs),
                          graphs=graphs, auxiliary=auxiliary))
    if any({g['name'] for g in rank['graphs']} != {g['name'] for g in ranks[0]['graphs']} for rank in ranks):
        raise ValueError('rank graph sets differ')
    variants = []
    for rank in ranks:
        per_rank = defaultdict(set)
        for graph in rank['graphs']:
            for symbol, hashes in graph['kernel_binary_identities'].items():
                per_rank[symbol].update(hashes)
        variants.append({key: sorted(value) for key, value in per_rank.items()})
    symbols = set().union(*(v.keys() for v in variants))
    differences = {symbol: [v.get(symbol, []) for v in variants] for symbol in sorted(symbols)
                   if any(v.get(symbol) != variants[0].get(symbol) for v in variants)}
    return dict(format_version=2, kind='capture-dependency-inventory', archive=str(root),
                evidence='CPU inspection of legacy capture oracle; not independent binding',
                independent_binding_proven=False, rank_variant_differences=differences, ranks=ranks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.archive), indent=2) + '\n'
    if args.output:
        if args.output.exists():
            raise ValueError('refuse to overwrite evidence')
        args.output.write_text(result, encoding='utf-8')
    else:
        print(result, end='')
