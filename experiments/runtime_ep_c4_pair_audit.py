"""Postprocess the completed C4 pair; archive identity differs by design."""
from pathlib import Path
import json

import runtime_ep_concurrency_three_way as experiment

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-c4-final-pair-20261212'


def main():
    before = json.loads((OUT / 'identity_before.json').read_text())
    experiment.measure.LEASE = before['lease']
    experiment.measure.ARCHIVE = (
        ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16')
    after = experiment.identity()
    after['status'] = after['status'].replace(
        '?? experiments/runtime_ep_c4_pair_audit.py\n', '')
    after['gpus'] = list(after['gpus'])
    differences = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    assert set(differences) == {'archive_complete_sha256'}, differences
    old = json.loads((OUT / 'four/ember/summary.json').read_text())['scenarios']
    new = json.loads((OUT / 'sixteen/ember/summary.json').read_text())['scenarios']
    audit = {'identity_changed_only_archive': True,
             'archive_sha256': differences['archive_complete_sha256'],
             'scenarios': {}}
    for n in ('1', '4', '16'):
        left, right = old[n], new[n]
        exact = sum(x['output'] == y['output'] for x, y in
                    zip(left['requests'], right['requests']))
        assert exact == int(n)
        audit['scenarios'][n] = {
            'four_tps': left['tokens_per_second'],
            'sixteen_tps': right['tokens_per_second'],
            'exact_outputs': exact}
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (OUT / 'identity_after.json').write_text(json.dumps(after, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
