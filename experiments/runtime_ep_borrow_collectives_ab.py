"""EP collective-lifetime candidate SAVE and matched LOAD throughput A/B."""
from pathlib import Path
import json

import runtime_ep_fused_acceptance as prepare
import runtime_ep_three_framework_comparison as measure

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-borrow-collectives-20261211'
ARCHIVE = OUT / 'archive-ep4-borrow'
BASELINE = ROOT / 'experiments/runs/ep-attention-dp-20261211-greedy/archive-ep4-attn-dp'


def add_flags(command):
    command = list(command)
    command[command.index('--port'):command.index('--port')] = ['--ep-attention-dp', '--ep-decode-relay']
    return command


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    prepare.allocation()
    OUT.mkdir()
    prepare.OUT, prepare.ARCHIVE = OUT, ARCHIVE
    original_save_command = prepare.command
    prepare.command = lambda mode, logs: add_flags(original_save_command(mode, logs))
    original_save_environment = prepare.environment
    prepare.environment = lambda: (lambda env: {**env,
        'EMBER_EP_EAGER_PREFILL': '0', 'EMBER_EP_BORROW_COLLECTIVES': '1'})(original_save_environment())
    prepare.run('save')

    measure.ARCHIVE = BASELINE
    original_command = measure.command
    measure.command = lambda arm, output: add_flags(original_command(arm, output))
    original_environment = measure.environment
    def environment(arm):
        env = original_environment(arm)
        env['EMBER_EP_EAGER_PREFILL'] = '0'
        env['EMBER_EP_BORROW_COLLECTIVES'] = '1' if measure.ARCHIVE == ARCHIVE else '0'
        return env
    measure.environment = environment
    before = measure.identity()
    measure.run_arm('ember', OUT / 'baseline')
    measure.ARCHIVE = ARCHIVE
    measure.run_arm('ember', OUT / 'candidate')
    after = measure.identity()
    assert before['sources'] == after['sources'] and before['runtime'] == after['runtime']
    (OUT / 'identity.json').write_text(json.dumps({'before': before, 'after': after}, indent=2))
    baseline = json.loads((OUT / 'baseline/summary.json').read_text())
    candidate = json.loads((OUT / 'candidate/summary.json').read_text())
    equal = (baseline['first_16']['output'] == candidate['first_16']['output'] and
             [x['output'] for x in baseline['four_128']['requests']] ==
             [x['output'] for x in candidate['four_128']['requests']])
    print(json.dumps({'baseline_ready': baseline['popen_to_ready_seconds'],
                      'candidate_ready': candidate['popen_to_ready_seconds'],
                      'baseline_tps': baseline['four_128']['tokens_per_second'],
                      'candidate_tps': candidate['four_128']['tokens_per_second'],
                      'tokens_equal': equal}), flush=True)
    assert equal


if __name__ == '__main__':
    main()
