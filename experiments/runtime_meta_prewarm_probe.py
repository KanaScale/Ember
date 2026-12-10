"""Paired direct LOAD with PyTorch meta first-use setup inside CUDA init wait."""
import json
import os
from pathlib import Path
import sys

import runtime_weight_path_probe as probe


probe.LEASE = 'r_ed5bdcc6944244c4934bdd6bd7c868c2'


def main(output):
    original = dict(os.environ)
    rows = {}
    names = ('meta-prewarm',) if '--candidate-only' in sys.argv else ('baseline', 'meta-prewarm')
    for name in names:
        os.environ.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
                          EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1')
        os.environ.pop('EMBER_MODEL_META_PREWARM', None)
        if name == 'meta-prewarm':
            os.environ['EMBER_MODEL_META_PREWARM'] = '1'
        probe.main(output / name)
        rows[name] = json.loads((output / name / 'run.json').read_text())
    os.environ.clear()
    os.environ.update(original)
    if 'baseline' not in rows:
        rows['baseline'] = json.loads((output / 'baseline' / 'run.json').read_text())
    baseline = json.loads((output / 'baseline' / 'summary.json').read_text())
    candidate = json.loads((output / 'meta-prewarm' / 'summary.json').read_text())
    assert baseline['passed'] and candidate['passed']
    assert baseline['first_tokens'] == candidate['first_tokens']
    assert baseline['tokens'] == candidate['tokens']
    (output / 'comparison.json').write_text(json.dumps({
        'baseline_startup_seconds': rows['baseline']['startup_seconds'],
        'candidate_startup_seconds': rows['meta-prewarm']['startup_seconds'],
        'rank0_stages': {name: row['rank_startup'][0]['stages'] for name, row in
                         (('baseline', baseline), ('meta-prewarm', candidate))}}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
