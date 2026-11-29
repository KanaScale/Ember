"""Offline feasibility study of common graph records plus opaque rank bindings.

This is NOT a loader, a production archive format, or a way to skip rank
capture. All rank records already exist. Unknown bytes remain opaque; no
pointer inference, kernel ABI decoding, or CUDA import is performed.
"""
import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from experiments.audit_rank_archive_structure import read_dag


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def factor(records):
    """Factor equal-shape JSON values without interpreting varying leaves.

    Each varying leaf becomes a slot; even rank 0 supplies its own slot value.
    Equal observed values are empirical constants, not semantic invariants.
    """
    if len(records) < 2:
        raise ValueError('requires at least two ranks')
    slots, bindings = [], [[] for _ in records]

    def visit(values, path):
        first = values[0]
        if any(type(v) is not type(first) for v in values):
            raise ValueError(f'incompatible field types at {path}')
        if isinstance(first, dict):
            if any(set(v) != set(first) for v in values):
                raise ValueError(f'incompatible object fields at {path}')
            return {key: visit([v[key] for v in values], path + [key]) for key in sorted(first)}
        if isinstance(first, list):
            if any(len(v) != len(first) for v in values):
                raise ValueError(f'incompatible array lengths at {path}')
            return [visit([v[i] for v in values], path + [i]) for i in range(len(first))]
        if all(v == first for v in values):
            return first
        slots.append(dict(path=path, value_type=type(first).__name__))
        for target, value in zip(bindings, values):
            target.append(value)
        return None

    skeleton = visit(records, [])
    return dict(skeleton=skeleton, slots=slots), bindings


def bind(template, values):
    if len(values) != len(template['slots']):
        raise ValueError('binding count mismatch')
    record = copy.deepcopy(template['skeleton'])
    for slot, value in zip(template['slots'], values):
        if type(value).__name__ != slot['value_type']:
            raise ValueError('binding type mismatch')
        if not slot['path']:
            record = value
            continue
        target = record
        for key in slot['path'][:-1]:
            target = target[key]
        target[slot['path'][-1]] = value
    return record


def evaluate(archive: Path, compression='gzip'):
    if compression == 'gzip':
        compress = lambda data: gzip.compress(data, mtime=0)
        codec = 'Python gzip level 9, independent per graph or joint per same-name rank group'
    elif compression == 'zstd':
        compress = lambda data: subprocess.run(
            ['zstd', '-3', '--long=25', '-q', '-c'], input=data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        codec = subprocess.check_output(['zstd', '--version'], text=True).strip() + '; -3 --long=25'
    else:
        raise ValueError('unsupported compression baseline')
    ranks = sorted(p for p in archive.glob('rank_*') if p.is_dir())
    if len(ranks) < 2:
        raise ValueError('requires multiple rank directories')
    names = sorted(p.name for p in ranks[0].glob('graph_[0-9]*.json'))
    if not names or any(sorted(p.name for p in r.glob('graph_[0-9]*.json')) != names for r in ranks):
        raise ValueError('graph names differ across ranks')
    totals, fields = Counter(), Counter()
    rows = []
    start = time.perf_counter()
    for name in names:
        raw = [(rank / name).read_bytes() for rank in ranks]
        records = [json.loads(data) for data in raw]
        dags = [read_dag((rank / name).with_suffix('.cugraph'), record['nodes'])
                for rank, record in zip(ranks, records)]
        if any(d['structural_sha256'] != dags[0]['structural_sha256'] for d in dags):
            raise ValueError(f'node/dependency structure mismatch: {name}')
        # Include the full dependency table even where upstream stripped it
        # from member JSON. All other JSON fields, including attrs, are retained.
        payloads = [dict(graph=record, binary_dependencies=dag['dependencies'])
                    for record, dag in zip(records, dags)]
        template, bindings = factor(payloads)
        for payload, values in zip(payloads, bindings):
            if encode(bind(template, values)) != encode(payload):
                raise ValueError(f'lossless reconstruction failed: {name}')
        normalized = [encode(p) for p in payloads]
        template_bytes = encode(template)
        binding_bytes = [encode(b) for b in bindings]
        # Same per-graph grouping for the joint compression baseline; it can
        # exploit cross-rank redundancy without any template semantics.
        joint = encode(payloads)
        bundle = encode(dict(template=template, bindings=bindings))
        counts = dict(
            original_json_bytes=sum(map(len, raw)),
            original_json_gzip_bytes=sum(len(compress(b)) for b in raw),
            normalized_bytes=sum(map(len, normalized)),
            normalized_individual_gzip_bytes=sum(len(compress(b)) for b in normalized),
            normalized_joint_gzip_bytes=len(compress(joint)),
            template_bytes=len(template_bytes), binding_bytes=sum(map(len, binding_bytes)),
            factored_bytes=len(bundle), factored_joint_gzip_bytes=len(compress(bundle)),
            binary_bytes=sum((rank / name).with_suffix('.cugraph').stat().st_size for rank in ranks),
            slots=len(template['slots']))
        counts = {key.replace('_gzip_', f'_{compression}_'): value for key, value in counts.items()}
        totals.update(counts)
        for slot in template['slots']:
            fields['.'.join('*' if isinstance(key, int) else key for key in slot['path'])] += 1
        rows.append(dict(graph=name, structural_sha256=dags[0]['structural_sha256'],
                         source_json_sha256=[hashlib.sha256(b).hexdigest() for b in raw],
                         counts=counts, exact_json_and_dependencies_reconstructed=True))
    total_archive = sum(p.stat().st_size for p in archive.rglob('*') if p.is_file())
    return dict(scope='CPU lossless JSON+dependency factorization, not executable or capture elimination',
                hostname=platform.node(), archive=str(archive), ranks=[r.name for r in ranks],
                compression=codec,
                graphs_per_rank=len(names), all_reconstructed=True, totals=dict(totals),
                original_archive_bytes=total_archive, varying_fields=dict(fields), graphs=rows,
                evaluation_wall_seconds=time.perf_counter() - start,
                caveats=['Equal values in existing captures are not proven invariants for future runs.',
                         'Opaque bindings still require all ranks captured; no resources are regenerated.',
                         'Sizes concern JSON plus dependencies, not a deployable binary archive.',
                         'Whole-file compression and existing Foundry binary loader are required baselines.',
                         'Evaluation duration includes compression and verification; it is not LOAD timing.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compression', choices=('gzip', 'zstd'), default='gzip')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    report = evaluate(args.archive, args.compression)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('ranks', 'graphs_per_rank', 'all_reconstructed', 'totals', 'varying_fields')}))
