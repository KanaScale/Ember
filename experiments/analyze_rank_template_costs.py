"""Extract existing TP4 LOAD stage evidence, without rerunning CUDA workloads."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def analyze(path):
    raw = path.read_bytes()
    lines = raw.decode(errors='replace').splitlines()
    patterns = {
        'parse_ms': r'Phase 1: 64 graphs parsed in ([\d.]+) ms',
        'build_ms': r'Phase 2: 9 templates \+ 55 on-demand = 64 graphs built in ([\d.]+) ms',
        'instantiate_busy_ms': r'instantiate thread busy ([\d.]+) ms',
        'restore_seconds': r'Loaded 64 SGLang graphs in ([\d.]+)s',
        'capture_loop_on_load_seconds': r'decode capture loop on LOAD: ([\d.]+)s',
        'per_shape_prep_seconds': r'decode capture loop on LOAD: .*per-shape prep ([\d.]+)s',
    }
    metrics = {key: [float(m[1]) for line in lines if (m := re.search(pattern, line))]
               for key, pattern in patterns.items()}
    if any(len(values) != 4 for values in metrics.values()):
        raise ValueError(f'expected four complete rank records for each phase: {path}')
    evidence = [line for line in lines if any(re.search(pattern, line) for pattern in patterns.values())]
    return dict(source=str(path), sha256=hashlib.sha256(raw).hexdigest(), metrics=metrics,
                ranges={key: dict(min=min(v), max=max(v)) for key, v in metrics.items()},
                evidence_lines=evidence,
                scope='per-stage samples; unlabelled Phase 1/2 lines cannot be paired to rank IDs; '
                      'stages overlap and rank wall times must not be summed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    report = dict(runs=[analyze(path) for path in args.logs],
                  scope='historical server-local timing; not a template performance experiment')
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps([r['ranges'] for r in report['runs']]))
