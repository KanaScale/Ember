"""Retest optimized EP16 after increasing the HTTP accept backlog."""
from pathlib import Path
import hashlib
import json
import subprocess
from urllib.request import urlopen

import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-http-backlog-v1-20261212'
ARCHIVE = ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16'
REFERENCE = ROOT / 'experiments/runs/ep-bucket-capacity-v1-20261212/ember/summary.json'
CLAIM = 'c_8782fdde709e443b8516fe44a737385a'


def command(arm, output):
    argv = benchmark_original_command(arm, output)
    argv[argv.index('--max-batch') + 1] = '16'
    return argv


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    assert ARCHIVE.joinpath('complete.json').is_file()
    benchmark.measure.LEASE = CLAIM
    benchmark.measure.ARCHIVE = ARCHIVE
    benchmark.OUT, benchmark.CLAIM = OUT, CLAIM
    benchmark.command = command
    original_scenarios = benchmark.scenarios

    def scenarios(arm, url):
        rows = original_scenarios(arm, url)
        with urlopen(url + '/profile', timeout=15) as response:
            benchmark.measure.write(OUT / 'profile_after.json', json.load(response))
        return rows

    benchmark.scenarios = scenarios
    try:
        benchmark.measure.allocation()
        OUT.mkdir()
        before = benchmark.identity()
        before['backlog_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        benchmark.measure.write(OUT / 'identity_before.json', before)
        benchmark.run_arm('ember')
        after = benchmark.identity()
        after['backlog_source_sha256'] = before['backlog_source_sha256']
        assert before == after
        benchmark.measure.write(OUT / 'identity_after.json', after)
        old = json.loads(REFERENCE.read_text())['scenarios']
        new = json.loads((OUT / 'ember/summary.json').read_text())['scenarios']
        audit = {}
        for concurrency in ('1', '4', '16'):
            left, right = old[concurrency]['requests'], new[concurrency]['requests']
            matches = sum(a['output'] == b['output'] for a, b in zip(left, right))
            audit[concurrency] = {'requests': len(right), 'exact_matches': matches,
                                  'tokens_per_second': new[concurrency]['tokens_per_second']}
            assert len(left) == len(right) == matches
        benchmark.measure.write(OUT / 'output_audit.json', audit)
        print(json.dumps(audit), flush=True)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


benchmark_original_command = benchmark.command

if __name__ == '__main__':
    main()
