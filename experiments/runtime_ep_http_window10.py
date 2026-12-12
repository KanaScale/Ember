"""Test a 10 ms admission window with the larger HTTP accept queue."""
from pathlib import Path
import json
import subprocess
from urllib.request import urlopen

import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-http-window10-v1-20261212'
ARCHIVE = ROOT / 'experiments/runs/ep-max-requests16-v3-20261212/archive-ep16'
CLAIM = 'c_810712fdc0c4481fa34b67e1bf7dcb9c'
old_command = benchmark.command
old_scenarios = benchmark.scenarios


def allocation():
    state = json.loads(subprocess.check_output(
        ['scheduler', 'status', '--gpus', '0', '1', '2', '3']))
    assert any(x['id'] == CLAIM and x['state'] == 'active' and
               x['active_gpu_ids'] == ['0', '1', '2', '3']
               for x in state['my_allocations'])


def command(arm, output):
    argv = old_command(arm, output)
    argv[argv.index('--max-batch') + 1] = '16'
    argv[argv.index('--admission-window-ms') + 1] = '10'
    return argv


def scenarios(arm, url):
    result = old_scenarios(arm, url)
    with urlopen(url + '/profile', timeout=15) as response:
        benchmark.measure.write(OUT / 'profile_after.json', json.load(response))
    return result


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists() and (ARCHIVE / 'complete.json').is_file()
    benchmark.measure.LEASE = CLAIM
    benchmark.measure.ARCHIVE = ARCHIVE
    benchmark.measure.allocation = allocation
    benchmark.OUT, benchmark.CLAIM = OUT, CLAIM
    benchmark.command, benchmark.scenarios = command, scenarios
    try:
        allocation()
        OUT.mkdir()
        before = benchmark.identity()
        benchmark.measure.write(OUT / 'identity_before.json', before)
        benchmark.run_arm('ember')
        after = benchmark.identity()
        assert before == after
        benchmark.measure.write(OUT / 'identity_after.json', after)
        result = json.loads((OUT / 'ember/summary.json').read_text())
        print(json.dumps({'ready': result['popen_to_ready_seconds'],
                          'c16_tps': result['scenarios']['16']['tokens_per_second']}), flush=True)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
