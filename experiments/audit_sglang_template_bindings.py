"""Inventory the model ABI gap; never guess semantics from parameter values.

Known communication wire layouts are not complete resource declarations.
The declarative proof kernels do not make these model kernels bindable.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiments.inspect_sglang_tp4_archive import PUSH_SYMBOL, PULL_SYMBOL


def family(name):
    if name in (PUSH_SYMBOL, PULL_SYMBOL):
        return 'communication'
    for match, label in (('embedding', 'embedding'), ('all_gather', 'all_gather'),
                         ('cublas', 'GEMM'), ('gemm', 'GEMM'), ('attention', 'attention'),
                         ('decode', 'attention'), ('rope', 'RoPE'), ('norm', 'normalization'),
                         ('copy', 'copy')):
        if match in name.lower():
            return label
    return 'other'


def audit(root):
    result = dict(scope='actual TP4 ABI inventory; no semantic parameter inference or CUDA execution',
                  archive=str(root), graphs=[], kernels={}, full_model_semantic_binding_ready=False)
    for batch in (1, 39):
        for rank in range(4):
            paths = list((root / f'rank_{rank}').glob(f'graph_*_FULL_t{batch}_r{batch}_UX_pcN.json'))
            if len(paths) != 1:
                raise ValueError(f'expected one rank {rank} batch {batch} graph')
            raw = paths[0].read_bytes()
            graph = json.loads(raw)
            counts, families = Counter(), Counter()
            for node in graph['nodes']:
                counts[node['type']] += 1
                if node['type'] != 'KernelNode':
                    continue
                params = node['params']
                name = params['function_name']
                families[family(name)] += 1
                row = result['kernels'].setdefault(name, dict(family=family(name), occurrences=0,
                    layouts=[], binary_identities=[], semantic_recipe_available=False,
                    status='known communication wire layout only; resource recipe incomplete'
                           if name in (PUSH_SYMBOL, PULL_SYMBOL) else 'no declared semantic ABI adapter'))
                row['occurrences'] += 1
                layout = [dict(index=a['index'], offset=a['offset'], size=a['size']) for a in params.get('kernelParams', [])]
                if layout not in row['layouts']:
                    row['layouts'].append(layout)
                identity = params['kernel_source_binary_hash']
                if identity not in row['binary_identities']:
                    row['binary_identities'].append(identity)
            result['graphs'].append(dict(rank=rank, batch=batch, file=paths[0].name,
                source_sha256=hashlib.sha256(raw).hexdigest(), node_types=dict(counts), kernel_families=dict(families)))
    result['blockers'] = ['Model parameter semantics cannot be inferred from equal or differing saved bytes.',
                          'Packed library parameters need actual ABI/resource provenance, not pointer heuristics.',
                          'Kernel-only proof backend does not materialize model event/attribute/PDL requirements.',
                          'Current core has no opaque-archive fallback: these graphs remain capture-bound.']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    report = audit(args.archive)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(graphs=len(report['graphs']), kernel_symbols=len(report['kernels']),
                         ready=report['full_model_semantic_binding_ready'], sample_graphs=report['graphs'][:1] + report['graphs'][4:5])))
