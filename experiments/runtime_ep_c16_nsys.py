"""Capture a full EP16 CUDA graph timeline after the qualified LOAD."""
from pathlib import Path
import hashlib
import json
import subprocess
from urllib.request import urlopen

import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-c16-nsys-v1-20261212'
ARCHIVE = ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16'
CLAIM = 'c_fd2b9548861347c5a732f5ba44c7fd69'


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    benchmark.OUT, benchmark.CLAIM = OUT, CLAIM
    benchmark.measure.LEASE, benchmark.measure.ARCHIVE = CLAIM, ARCHIVE
    previous_command = benchmark.command
    previous_scenarios = benchmark.scenarios

    def command(arm, output):
        argv = previous_command(arm, output)
        argv[argv.index('--max-batch') + 1] = '16'
        return ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none',
                '--cpuctxsw=none', '--cuda-graph-trace=node',
                '--output=' + str(OUT / 'trace'), *argv]

    def scenarios(arm, url):
        rows = previous_scenarios(arm, url)
        with urlopen(url + '/profile', timeout=15) as response:
            benchmark.measure.write(OUT / 'profile_after.json', json.load(response))
        return rows

    benchmark.command, benchmark.scenarios = command, scenarios
    try:
        benchmark.measure.allocation()
        OUT.mkdir()
        before = benchmark.identity()
        before['diagnostic_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        benchmark.measure.write(OUT / 'identity_before.json', before)
        benchmark.run_arm('ember')
        after = benchmark.identity()
        after['diagnostic_source_sha256'] = before['diagnostic_source_sha256']
        assert before == after
        benchmark.measure.write(OUT / 'identity_after.json', after)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
