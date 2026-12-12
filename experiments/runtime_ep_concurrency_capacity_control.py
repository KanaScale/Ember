"""Capacity controls: SGLang 16 resident requests, vLLM four total."""
import hashlib
import subprocess

import runtime_ep_concurrency_three_way as experiment

ROOT = experiment.ROOT
OUT = ROOT / 'experiments/runs/ep-concurrency-capacity-control-20261212'
CLAIM = 'c_c57635db8d034dfda8cd49f110b737df'
experiment.OUT = OUT
experiment.CLAIM = CLAIM
experiment.measure.LEASE = CLAIM
original_command = experiment.command


def command(arm, output):
    cmd = original_command(arm, output)
    if arm == 'sglang':
        cmd[cmd.index('--max-running-requests') + 1] = '16'
    if arm == 'vllm':
        cmd[cmd.index('--max-num-seqs') + 1] = '1'
    return cmd


experiment.command = command


def identity():
    result = experiment.identity()
    result['control_source_sha256'] = hashlib.sha256(
        (ROOT / 'experiments/runtime_ep_concurrency_capacity_control.py').read_bytes()).hexdigest()
    return result


def main():
    assert not OUT.exists()
    try:
        experiment.measure.allocation()
        OUT.mkdir()
        before = identity()
        experiment.measure.write(OUT / 'identity_before.json', before)
        experiment.measure.write(OUT / 'fixture.json', {
            'claim': CLAIM, 'gpus': ['0', '1', '2', '3'],
            'concurrency': [1, 4, 16], 'output_tokens_each': 128,
            'resident_request_limits': {'sglang': 16, 'vllm': '4 total (1 per DP replica)'},
        })
        for arm in ('sglang', 'vllm'):
            experiment.run_arm(arm)
            assert identity() == before
        experiment.measure.write(OUT / 'identity_after.json', identity())
    finally:
        subprocess.run(['scheduler', 'claim', 'release', CLAIM], check=True)


if __name__ == '__main__':
    main()
