"""Summarize throughput and exact sequence counts of a completed TP2 screen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def analyze(root):
    screen = json.loads((root / 'summary.json').read_text())
    rows = []
    for index, arm in enumerate(screen['arms']):
        measure = json.loads((root / f"arm{index}-{arm['mode']}" / 'measure/summary.json').read_text())
        sequences = {}
        for run in measure['runs']:
            counts = sequences.setdefault(str(run['concurrency']), Counter())
            for request in run['requests']:
                seq = request['token_ids']
                digest = hashlib.sha256(json.dumps(seq).encode()).hexdigest()
                counts[digest] += 1
        rows.append(dict(index=index, mode=arm['mode'],
                         tokens_per_second={k: v['output_tokens_per_second'] for k, v in arm['medians_by_concurrency'].items()},
                         strict_outputs=measure['all_outputs_match_reference'],
                         sequence_counts=sequences))
    return dict(source=str(root), all_passed=screen['all_passed'], arms=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'arms'}))
    for arm in result['arms']:
        print(json.dumps({k: v for k, v in arm.items() if k != 'sequence_counts'}))
