"""Summarize observed collective kernels, keeping per-rank evidence and hashes."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def analyze(root):
    summary = json.loads((root / 'summary.json').read_text())
    if not summary.get('all_passed'):
        raise ValueError('profiling run did not complete')
    ranks = len(summary['gpu_ids'])
    arms = []
    for arm in summary['arms']:
        files = sorted((root / arm['mode'] / 'trace').glob('*.trace.json.gz'))
        if len(files) != ranks:
            raise ValueError(f"expected {ranks} traces for {arm['mode']}, got {len(files)}")
        records = []
        for path in files:
            with gzip.open(path, 'rt') as stream:
                events = json.load(stream)['traceEvents']
            kernels = Counter(e['name'] for e in events if e.get('cat') == 'kernel'
                              and any(s in e.get('name', '').lower()
                                      for s in ('all_reduce', 'allreduce')))
            if not kernels:
                raise ValueError(f'no collective kernels in {path}')
            records.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                kernels=dict(kernels)))
        arms.append(dict(mode=arm['mode'], traces=records))
    return dict(source=str(root), gpu_ids=summary['gpu_ids'],
                use='dispatch evidence only; not performance timing', arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.root), indent=2) + '\n')
