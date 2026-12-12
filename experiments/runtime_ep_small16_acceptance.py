"""Small-batch native MoE EP16 SAVE/LOAD and C16 throughput on GPU0-3."""
from pathlib import Path
import hashlib
import json
import subprocess

import runtime_ep_fused_acceptance as prepare
import runtime_ep_concurrency_three_way as benchmark

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-small16-v1-20261212'
ARCHIVE = OUT / 'archive-ep16'
REFERENCE = ROOT / 'experiments/runs/ep-bucket-capacity-v1-20261212/ember/summary.json'
CLAIM = 'c_34dbce7732754794b485dcaef29b1bca'


def max_sixteen(command):
    command = list(command)
    command[command.index('--max-batch') + 1] = '16'
    return command


def main():
    assert Path.cwd().resolve() == ROOT.resolve()
    assert not OUT.exists()
    try:
        benchmark.measure.LEASE = CLAIM
        benchmark.measure.allocation()
        OUT.mkdir()
        prepare.GPU_IDS = ('0', '1', '2', '3')
        prepare.OUT, prepare.ARCHIVE = OUT, ARCHIVE
        old_prepare_command = prepare.command
        old_prepare_environment = prepare.environment
        prepare.command = lambda mode, logs: max_sixteen(old_prepare_command(mode, logs) +
            ['--ep-attention-dp', '--ep-decode-relay', '--admission-window-ms', '5'])

        def save_environment():
            env = old_prepare_environment()
            env.update(EMBER_EP_EAGER_PREFILL='0', EMBER_EP_SMALL_EXPERTS='1',
                EMBER_EP_EXECUTION_FUSION='1', EMBER_EP_INPUT_STAGING='1',
                EMBER_EP_PLAN_REUSE='1', EMBER_EP_VOCAB_SHARD='1')
            return env

        prepare.environment = save_environment
        prepare.run('save')

        benchmark.OUT, benchmark.CLAIM = OUT, CLAIM
        benchmark.measure.ARCHIVE = ARCHIVE
        old_benchmark_command = benchmark.command
        benchmark.command = lambda arm, output: max_sixteen(old_benchmark_command(arm, output))
        before = benchmark.identity()
        before['acceptance_source_sha256'] = hashlib.sha256(
            (ROOT / 'experiments/runtime_ep_small16_acceptance.py').read_bytes()).hexdigest()
        benchmark.measure.write(OUT / 'identity_before.json', before)
        benchmark.run_arm('ember')
        after = benchmark.identity()
        after['acceptance_source_sha256'] = before['acceptance_source_sha256']
        assert before == after
        benchmark.measure.write(OUT / 'identity_after.json', after)
        summary = json.loads((OUT / 'ember/summary.json').read_text())
        old = json.loads(REFERENCE.read_text())['scenarios']
        audit = {}
        for concurrency, new in summary['scenarios'].items():
            left, right = old[concurrency]['requests'], new['requests']
            matches = sum(a['output'] == b['output'] for a, b in zip(left, right))
            audit[concurrency] = {'requests': len(right), 'exact_matches': matches}
            assert len(left) == len(right) == matches
        benchmark.measure.write(OUT / 'output_audit.json', audit)
        print(json.dumps({'ready_seconds': summary['popen_to_ready_seconds'],
                          'c1_tps': summary['scenarios']['1']['tokens_per_second'],
                          'c4_tps': summary['scenarios']['4']['tokens_per_second'],
                          'c16_tps': summary['scenarios']['16']['tokens_per_second'],
                          'capture_calls': summary['capture_calls'],
                          'output_audit': audit}), flush=True)
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
