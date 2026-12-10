"""Matched Ember before/after LOAD and stock SGLang startup on h20."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments import runtime_startup_pipeline_gpu as ember
from experiments.comparison_v2 import old, stream_request, synchronous_wave


ROOT = Path('/home/kanascale/Ember')
GPUS = ('0', '1', '2', '3')
LEASE = 'r_5f0b304513544594b01e8b2e44daaef7'
SG_COMMAND = ROOT / 'experiments/runs/fixed-memory-matrix-20261209/b32/long_c64/sglang/command.json'
SG_PYTHON = '/data/nvme2/kanascale/envs/sglang-upstream-1.0.0/bin/python'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', *GPUS]))
    lease = next(row for row in state['my_allocations'] if row['id'] == LEASE)
    assert lease['state'] == 'active' and set(lease['active_gpu_ids']) == set(GPUS)
    assert state['monitor']['fresh'] and not any(state['monitor']['processes'][g] for g in GPUS)
    return state


def sglang(output):
    allocation()
    output.mkdir()
    command = json.loads(SG_COMMAND.read_text())['argv']
    assert command[0] == SG_PYTHON
    command[command.index('--port') + 1] = '32389'
    command.append('--disable-radix-cache')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    env['CUDA_VISIBLE_DEVICES'] = ','.join(GPUS)
    version = subprocess.check_output([SG_PYTHON, '-c',
        'import importlib.metadata; print(importlib.metadata.version("sglang"))'], text=True).strip()
    write(output / 'command.json', {'argv': command, 'env': {'CUDA_VISIBLE_DEVICES': env['CUDA_VISIBLE_DEVICES']},
         'version': version, 'source_command': str(SG_COMMAND),
         'source_command_sha256': hashlib.sha256(SG_COMMAND.read_bytes()).hexdigest()})
    process = None
    try:
        with (output / 'run.log').open('w') as log:
            began = time.perf_counter()
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            url = 'http://127.0.0.1:32389'
            old.wait_ready(process, url, 'sglang_plain', timeout=480)
            ready = time.perf_counter()
            ready_memory = old.gpu_memory(GPUS)
            prompts = [f'Explain CUDA Graph persistence in one sentence. {i}. ' * 24
                       for i in range(4)]
            first_began = time.perf_counter()
            first = stream_request(url, 'sglang_plain',
                {'text': prompts[0], 'input_ids': []}, 32, 'rank-pack-first')
            first_seconds = time.perf_counter() - first_began
            assert not first['error'], first['error']
            case = {'prompts': [{'text': prompt, 'input_ids': []} for prompt in prompts],
                    'output_tokens': 32}
            wave = synchronous_wave(url, 'sglang_plain', case,
                                    tuple(map(int, GPUS)), 'rank-pack-four')
            assert wave['all_complete'], [row['error'] for row in wave['requests']]
            rows = wave['requests']
            elapsed = (max(row['finished_ns'] for row in rows) - min(row['sent_ns'] for row in rows)) / 1e9
            result = {'passed': True, 'version': version, 'startup_seconds': ready - began,
                      'ready_memory_mib': ready_memory,
                      'first_request_seconds': first_seconds, 'first_tokens': [first['tokens']],
                      'generation_seconds': elapsed,
                      'tokens': [row['tokens'] for row in rows],
                      'tokens_per_second': sum(len(row['tokens']) for row in rows) / elapsed,
                      'peak_request_memory_mib': wave['peak_memory_mib'],
                      'first_request': first, 'four_requests': rows}
            write(output / 'summary.json', result)
            return result
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve()
    assert os.environ.get('EMBER_EXPERIMENT_GPUS') == ','.join(GPUS)
    if output.exists():
        assert json.loads((output / 'ember/comparison.json').read_text())['passed']
        identity = json.loads((output / 'ember/identity.json').read_text())
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                   for path, digest in identity['hashes'].items()
                   if not path.endswith('runtime_startup_pipeline_gpu.py'))
        write(output / 'resume.json', {'reason': 'Ember GPU processes drained after completed LOADs',
              'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    else:
        output.mkdir()
        write(output / 'experiment.json', {'hypothesis': 'SAVE rank-local packing removes LOAD shard slicing',
              'model': '/home/kanascale/models/Qwen3-32B', 'gpus': GPUS, 'lease': LEASE,
              'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'source_status': subprocess.check_output(['git', 'status', '--short'], text=True),
              'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    try:
        allocation()
        if not (output / 'ember/comparison.json').exists():
            ember.main(output / 'ember', LEASE, 'packed', cleanup=False)
        baseline = json.loads((output / 'ember/baseline-load/summary.json').read_text())
        candidate = json.loads((output / 'ember/candidate-load/summary.json').read_text())
        sg_directory = output / ('sglang-retry' if (output / 'sglang').exists() else 'sglang')
        sg = sglang(sg_directory)
        equal = (baseline['tokens'] == candidate['tokens'] == sg['tokens']
                 and baseline['first_tokens'] == candidate['first_tokens'] == sg['first_tokens'])
        comparison = {'passed': equal, 'tokens_equal': equal,
                      'startup_seconds': {'ember_before': json.loads((output / 'ember/runs.json').read_text())[1]['startup_seconds'],
                                          'ember_after': json.loads((output / 'ember/runs.json').read_text())[3]['startup_seconds'],
                                          'sglang': sg['startup_seconds']},
                      'first_request_seconds': {'ember_before': baseline['first_request_seconds'],
                                                'ember_after': candidate['first_request_seconds'],
                                                'sglang': sg['first_request_seconds']},
                      'tokens_per_second': {'ember_before': baseline['tokens_per_second'],
                                            'ember_after': candidate['tokens_per_second'],
                                            'sglang': sg['tokens_per_second']},
                      'ready_memory_mib': {'ember_before': baseline['ready_memory_mib'],
                                           'ember_after': candidate['ready_memory_mib'],
                                           'sglang': sg['ready_memory_mib']},
                      'sglang_peak_request_memory_mib': sg['peak_request_memory_mib']}
        write(output / 'comparison.json', comparison)
        assert equal, 'Ember / SGLang output token IDs differ'
        print(json.dumps(comparison), flush=True)
    finally:
        write(output / 'cleanup.json', {'reservation_preserved': LEASE,
              'gpu_processes': subprocess.check_output(['nvidia-smi', '-i', ','.join(GPUS),
                  '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()})


if __name__ == '__main__':
    main(Path(sys.argv[1]))
