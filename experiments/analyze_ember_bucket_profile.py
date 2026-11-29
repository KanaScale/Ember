"""Check fixed-group outputs/shapes before comparing server-local replay calls."""
import argparse
import json
from pathlib import Path
import statistics


def analyze(root, references):
    arms, sequences = [], []
    for profile in sorted(root.glob('*-profile.json')):
        prefix = profile.name.removesuffix('-profile.json')
        payload = json.loads((root / (prefix + '-output.json')).read_text())
        report = json.loads(profile.read_text())
        groups = payload['groups']
        if len(groups) != 16 or len(report['requests']) != 36:
            raise ValueError('expected four repeats of the four-group workload')
        tokens_match = all(tokens == references[prompt] for group in groups
                           for prompt, tokens in zip(group['prompts'], group['token_ids']))
        if not tokens_match or payload['free_blocks'] != 15:
            raise ValueError(f'output or KV release failure: {prefix}')
        # Groups complete sequentially; the first nine completed requests are
        # precisely the first four groups. Never exclude warmup by time guesses.
        warmup = {r['request_id'] for r in report['requests'][:9]}
        steps, last = [], None
        for step in report['graph_steps']:
            if not step['graph_replay']:
                continue
            switch = last is not None and step['bucket'] != last
            last = step['bucket']
            if any(r in warmup for r in step['request_ids']):
                continue
            steps.append(dict(**step, switched=switch))
        sequence = [(s['batch_size'], s['bucket'], len(s['request_ids'])) for s in steps]
        if len(sequence) != 36 or sum(s['switched'] for s in steps) != 12:
            raise ValueError(f'unexpected measured execution sequence: {prefix}')
        sequences.append(sequence)
        medians = {}
        for switched in (False, True):
            selected = [s for s in steps if s['switched'] == switched]
            medians['switch' if switched else 'repeat'] = {
                field.removesuffix('_seconds') + '_us': statistics.median(s[field] for s in selected) * 1e6
                for field in ('launch_seconds', 'sample_sync_seconds', 'total_seconds')}
        arms.append(dict(arm=prefix, requests=36, tokens=sum(len(t) for g in groups for t in g['token_ids']),
                         matches_reference=True, blocks_released=True, measured_steps=len(steps),
                         switches=12, medians=medians))
    if len(arms) != 4 or any(s != sequences[0] for s in sequences):
        raise ValueError('requires four arms with identical measured execution shapes')
    return dict(all_passed=True, scope='same-host synchronous diagnostic; no serving throughput claim',
                identical_execution_sequence=sequences[0], arms=arms)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--reference-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('output must be new')
    result = analyze(a.root, json.loads(a.reference_summary.read_text())['references'])
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['arms']))
