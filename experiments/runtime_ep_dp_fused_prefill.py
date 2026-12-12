"""EP attention-DP LOAD with fused expert prefill on the existing archive."""
from pathlib import Path
import json

import runtime_ep_three_framework_comparison as measure

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-attention-dp-fused-matched-20261211'
ARCHIVE = ROOT / 'experiments/runs/ep-attention-dp-20261211-greedy/archive-ep4-attn-dp'
BASELINE_ARCHIVE = ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused'


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    measure.allocation()
    OUT.mkdir()
    original_command = measure.command
    original_environment = measure.environment
    def environment(arm):
        env = original_environment(arm)
        env['EMBER_EP_EAGER_PREFILL'] = '0'
        return env
    measure.environment = environment
    measure.ARCHIVE = BASELINE_ARCHIVE
    before = measure.identity()
    measure.run_arm('ember', OUT / 'baseline')
    measure.ARCHIVE = ARCHIVE
    measure.command = lambda arm, output: (lambda cmd: cmd[:cmd.index('--port')] +
        ['--ep-attention-dp'] + cmd[cmd.index('--port'):])(original_command(arm, output))
    measure.run_arm('ember', OUT / 'candidate')
    after = measure.identity()
    assert before['sources'] == after['sources'] and before['runtime'] == after['runtime']
    (OUT / 'identity.json').write_text(json.dumps({'before': before, 'after': after}, indent=2))
    baseline = json.loads((OUT / 'baseline/summary.json').read_text())
    fused = json.loads((OUT / 'candidate/summary.json').read_text())
    same = (baseline['first_16']['output'] == fused['first_16']['output'] and
            [x['output'] for x in baseline['four_128']['requests']] ==
            [x['output'] for x in fused['four_128']['requests']])
    assert same
    print(json.dumps({'baseline_ready': baseline['popen_to_ready_seconds'],
                      'candidate_ready': fused['popen_to_ready_seconds'],
                      'baseline_tps': baseline['four_128']['tokens_per_second'],
                      'candidate_tps': fused['four_128']['tokens_per_second'],
                      'tokens_equal': same}), flush=True)


if __name__ == '__main__':
    main()
