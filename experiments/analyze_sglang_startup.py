"""Compare the six-arm TP4 warm-process restart experiment."""
import argparse
import json
from pathlib import Path
import statistics


def analyze(root):
    records = []
    reference = None
    for name in ('forward', 'repaired', 'reverse'):
        summary = json.loads((root / name / 'summary.json').read_text())
        if not summary['all_passed'] or not summary['startup_probe']:
            raise ValueError(f'{name}: incomplete startup probe')
        for i, arm in enumerate(summary['arms']):
            first = arm['first_request']
            reference = first['token_ids'] if reference is None else reference
            if first['token_ids'] != reference:
                raise ValueError('first-request tokens differ')
            if arm['mode'] == 'load' and (not arm['foundry_active'] or arm['foundry_fallback']):
                raise ValueError('LOAD was inactive or fell back')
            kind = 'restored-load' if name == 'repaired' else arm['mode']
            row = dict(group=name, index=i, mode=kind, ready_seconds=arm['ready_seconds'],
                       first_token_seconds=arm['process_to_first_token_seconds'],
                       first_completion_seconds=arm['process_to_first_completion_seconds'])
            if kind == 'restored-load':
                log = (root / name / f"arm{i}-{arm['mode']}" / 'server.log').read_text(encoding='utf-8')
                marker = '[Ember TP4 preparation timing] '
                times = [json.loads(line.split(marker, 1)[1])
                         for line in log.splitlines() if marker in line]
                if sorted(t['rank'] for t in times) != [0, 1, 2, 3]:
                    raise ValueError('missing or duplicate rank preparation timing')
                row['rank_preparation'] = times
            records.append(row)
    if len(records) != 6:
        raise ValueError('expected six independent starts')
    medians = {mode: {metric: statistics.median(r[metric] for r in records if r['mode'] == mode)
                      for metric in ('ready_seconds', 'first_token_seconds', 'first_completion_seconds')}
               for mode in ('native-custom', 'load', 'restored-load')}
    return dict(source=str(root), scope='warm-cache process restart; not cold storage',
                all_first_requests_exact=True, first_request_tokens=reference,
                records=records, medians=medians)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
