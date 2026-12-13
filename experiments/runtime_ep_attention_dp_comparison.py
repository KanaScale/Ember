"""One SAVE and one matched baseline/candidate EP4 LOAD comparison on h20."""
from pathlib import Path
import hashlib
import json
import sys

import runtime_ep_fused_acceptance as prepare
import runtime_ep_three_framework_comparison as measure


ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-attention-dp-20261211-greedy'
ARCHIVE = OUT / 'archive-ep4-attn-dp'
BASELINE = ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused'


def candidate_command(command):
    result = list(command)
    result.insert(result.index('--port'), '--ep-attention-dp')
    return result


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    prepare.allocation()
    OUT.mkdir(parents=True)
    original_prepare_command = prepare.command
    prepare.OUT = OUT
    prepare.ARCHIVE = ARCHIVE
    prepare.command = lambda mode, logs: candidate_command(original_prepare_command(mode, logs))
    prepare.run('save')

    before = measure.identity()
    measure.run_arm('ember', OUT / 'baseline')
    measure.ARCHIVE = ARCHIVE
    original_measure_command = measure.command
    measure.command = lambda arm, output: candidate_command(original_measure_command(arm, output))
    measure.run_arm('ember', OUT / 'candidate')
    after = measure.identity()
    (OUT / 'identity.json').write_text(json.dumps({
        'before': before, 'after': after,
        'extra_sources': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ('ember/distributed/engine.py', 'ember/scheduling/scheduler.py',
                                       'experiments/runtime_ep_attention_dp_comparison.py')},
    }, indent=2, ensure_ascii=False) + '\n')
    assert before['commit'] == after['commit']
    assert before['sources'] == after['sources']
    assert before['runtime'] == after['runtime']
    baseline = json.loads((OUT / 'baseline/summary.json').read_text())
    candidate = json.loads((OUT / 'candidate/summary.json').read_text())
    comparison = {'baseline': baseline, 'candidate': candidate,
                  'first_token_ids_equal': baseline['first_16']['output'] == candidate['first_16']['output'],
                  'four_token_ids_equal': [x['output'] for x in baseline['four_128']['requests']] ==
                                           [x['output'] for x in candidate['four_128']['requests']]}
    (OUT / 'comparison.json').write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + '\n')
    assert comparison['first_token_ids_equal'] and comparison['four_token_ids_equal']
    print(json.dumps({'baseline_ready': baseline['popen_to_ready_seconds'],
                      'candidate_ready': candidate['popen_to_ready_seconds'],
                      'baseline_tps': baseline['four_128']['tokens_per_second'],
                      'candidate_tps': candidate['four_128']['tokens_per_second'],
                      'first_equal': comparison['first_token_ids_equal'],
                      'four_equal': comparison['four_token_ids_equal']}), flush=True)


if __name__ == '__main__':
    main()
