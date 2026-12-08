"""Prepare, run, and analyze isolated three-arm output-token checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess

from three_way_metrics import (
    allocation, config, environment, fixture_prompt, gpu_processes,
    identity, stop_server, verify_stock, write,
)


RUNS = (
    ('plain-1', 'sglang_plain', 'native'),
    ('foundry-save', 'sglang_foundry', 'save'),
    ('ember-save', 'ember', 'save'),
    ('plain-2', 'sglang_plain', 'native'),
    ('foundry-load-1', 'sglang_foundry', 'load'),
    ('ember-load-1', 'ember', 'load'),
    ('foundry-load-2', 'sglang_foundry', 'load'),
    ('ember-load-2', 'ember', 'load'),
)


def root_config(path):
    cfg = config(path)
    cfg['output'] = str(Path(cfg['output']) / 'token-correctness')
    return cfg


def prepare(cfg):
    root = Path(cfg['output'])
    target = root / 'fixture.json'
    if target.exists():
        raise FileExistsError(target)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    shapes = [
        ('page_15', [15], 32), ('page_16', [16], 32), ('page_17', [17], 32),
        ('chunk_127', [127], 32), ('chunk_128', [128], 32),
        ('chunk_129', [129], 32), ('long_decode', [128], 128),
        ('mixed_c16', [128, 512, 1024, 2048] * 4, 32),
        ('shared_prefix_c4_cold', [2048] * 4, 32),
        ('shared_prefix_c4_warm', [2048] * 4, 32),
        ('unique_c64', [2048] * 64, 32), ('context_4096', [4064], 32),
    ]
    common_source = tok.encode('A shared passage about a library and a river. ' * 400,
                               add_special_tokens=True)
    common_text = tok.decode(common_source[:1600])
    cases = []
    for name, lengths, output_tokens in shapes:
        prompts = [fixture_prompt(tok, f'{name} request {i:03d}', length,
                                  common_text=common_text if name.startswith('shared_prefix') else None)
                   for i, length in enumerate(lengths)]
        if name == 'shared_prefix_c4_warm':
            prompts = next(c['prompts'] for c in cases if c['name'] == 'shared_prefix_c4_cold')
        if name == 'shared_prefix_c4_cold':
            first = prompts[0]['input_ids']
            shared = min(next((j for j, (a, b) in enumerate(zip(first, p['input_ids']))
                               if a != b), len(first)) for p in prompts[1:])
            if shared < 1536 or len({tuple(p['input_ids']) for p in prompts}) != 4:
                raise ValueError('common-prefix fixture is not distinct with >=1536 shared tokens')
        cases.append({'name': name, 'prompts': prompts, 'output_tokens': output_tokens,
                      'cache': 'warm' if name.endswith('_warm') else 'cold'})
    controls = {
        'historical_25': 'Continue this ordered list of colors: red, orange, yellow, green, blue, indigo, violet. Next colors:',
        'english': 'Explain why the sky appears blue during the day and red at sunset.',
        'math': 'Calculate carefully: 17 times 23 equals 391. Explain how to check the answer.',
        'code': 'Write a Python function that returns the largest element in a non-empty list of integers.',
        'chinese': '机器学习模型的推理过程包括预填充和解码。请解释二者的区别。',
    }
    for name, prompt in controls.items():
        ids = tok.encode(prompt, add_special_tokens=True)
        if tok.encode(tok.decode(ids), add_special_tokens=True) != ids:
            raise ValueError(f'tokenizer round trip failed: {name}')
        cases.append({'name': name, 'prompts': [{'text': prompt, 'input_ids': ids}],
                      'output_tokens': 32, 'cache': 'cold'})
    for case in cases:
        if any(len(p['input_ids']) + case['output_tokens'] > 4096 for p in case['prompts']):
            raise ValueError(f"context overflow: {case['name']}")
    fixture = {'model': cfg['model'], 'tokenizer': type(tok).__name__,
               'cases': cases, 'common_prefix_tokens': shared}
    fixture['sha256'] = hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest()
    write(target, fixture)
    print(json.dumps({'fixture': str(target), 'cases': len(cases),
                      'sha256': fixture['sha256']}))


def run_arm(cfg, config_path, fixture_path, name, arm, mode):
    root = Path(cfg['output'])
    directory = root / 'runs' / name
    if gpu_processes(cfg['gpus']):
        raise RuntimeError('GPU 4–7 already have compute processes')
    archive = root / ('ember-archive' if arm == 'ember' else 'foundry.toml')
    python = cfg['ember_python'] if arm == 'ember' else cfg['sglang_python']
    worker = Path(cfg['ember_source']) / 'experiments/three_way_token_correctness_arm.py'
    command = [python, str(worker), '--config', str(config_path), '--fixture', str(fixture_path),
               '--output', str(directory), '--archive', str(archive), '--arm', arm,
               '--mode', mode]
    env = environment(cfg, arm)
    write(root / 'commands' / f'{name}.json', {'command': command,
          'pythonpath': env['PYTHONPATH'], 'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES']})
    process = None
    try:
        with (root / 'logs' / f'{name}.log').open('w') as stream:
            process = subprocess.Popen(command, cwd=cfg['ember_source'] if arm == 'ember'
                                       else cfg['sglang_source'], env=env,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise TimeoutError(f'{name} exceeded 1200 seconds')
        if code:
            raise RuntimeError(f'{name} exited {code}; see logs/{name}.log')
        result = json.loads((directory / 'summary.json').read_text())
        if not result['passed']:
            raise AssertionError(f'{name} did not pass its local checks')
        if arm == 'sglang_foundry' and mode == 'load':
            log = (root / 'logs' / f'{name}.log').read_text()
            if log.count('Loaded 7 SGLang graphs') != 4:
                raise AssertionError(f'{name} did not restore four rank graph sets')
        return {'name': name, 'arm': arm, 'mode': mode, 'passed': True,
                'case_count': len(result['cases'])}
    finally:
        if process is not None:
            stop_server(process, cfg['gpus'])


def run(cfg, config_path):
    root = Path(cfg['output'])
    fixture_path = root / 'fixture.json'
    fixture = json.loads(fixture_path.read_text())
    expected = hashlib.sha256(json.dumps({k: v for k, v in fixture.items() if k != 'sha256'},
                                     sort_keys=True).encode()).hexdigest()
    if fixture['sha256'] != expected or fixture['model'] != cfg['model']:
        raise AssertionError('fixture identity changed')
    if (root / 'runs').exists() or (root / 'foundry.toml').exists():
        raise FileExistsError('correctness run already exists; use a fresh output directory')
    before = identity(cfg)
    stock = verify_stock(cfg)
    for folder in ('runs', 'logs', 'commands'):
        (root / folder).mkdir(parents=True)
    (root / 'foundry.toml').write_text(
        f'base_addr = 0x600000000000\nregion_size = "256GB"\n'
        f'workspace_root = "{root / "sglang-archive"}"\n')
    write(root / 'identity-before.json', before)
    write(root / 'stock-preflight.json', stock)
    created_claims, completed = [], []
    try:
        state, lease = allocation(cfg, created_claims)
        write(root / 'scheduler-before.json', state)
        write(root / 'allocation.json', lease)
        for name, arm, mode in RUNS:
            allocation(cfg, created_claims)
            result = run_arm(cfg, config_path, fixture_path, name, arm, mode)
            completed.append(result)
            write(root / 'progress.json', completed)
            print(json.dumps(result), flush=True)
    finally:
        try:
            write(root / 'identity-after.json', identity(cfg))
            write(root / 'stock-postcheck.json', verify_stock(cfg))
        finally:
            remaining = gpu_processes(cfg['gpus'])
            released = []
            if not remaining:
                for claim in created_claims:
                    subprocess.run(['scheduler', 'claim', 'release', claim], check=True)
                    released.append(claim)
            write(root / 'cleanup.json', {'created_claims': created_claims,
                  'released_claims': released, 'reserves_cancelled': [],
                  'gpu_processes': remaining})
            if remaining:
                raise RuntimeError('GPU processes remain; retain this task claim')
    if json.loads((root / 'identity-after.json').read_text()) != before:
        raise AssertionError('source/runtime identity changed')
    write(root / 'run-complete.json', {'passed': True, 'arms': len(RUNS),
                                       'cases': len(fixture['cases'])})


def first_mismatch(left, right):
    for request_id, (a, b) in enumerate(zip(left, right)):
        if a != b:
            position = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                            min(len(a), len(b)))
            return {'request': request_id, 'position': position,
                    'left_token': a[position] if position < len(a) else None,
                    'right_token': b[position] if position < len(b) else None}
    return None


def analyze(cfg):
    root = Path(cfg['output'])
    if not json.loads((root / 'run-complete.json').read_text())['passed']:
        raise RuntimeError('correctness run did not complete')
    fixture = json.loads((root / 'fixture.json').read_text())
    rows = {name: json.loads((root / 'runs' / name / 'summary.json').read_text())
            for name, _, _ in RUNS}
    if any(not row['passed'] or row['fixture_sha256'] != fixture['sha256'] for row in rows.values()):
        raise AssertionError('incomplete or mismatched arm')
    strict_pairs = [
        ('plain-1', 'plain-2'), ('foundry-save', 'foundry-load-1'),
        ('foundry-save', 'foundry-load-2'), ('ember-save', 'ember-load-1'),
        ('ember-save', 'ember-load-2'), ('plain-1', 'foundry-save'),
        ('plain-1', 'foundry-load-1'),
    ]
    strict = {}
    for left, right in strict_pairs:
        mismatches = {}
        for case in fixture['cases']:
            name = case['name']
            a = rows[left]['cases'][name]['tokens']
            b = rows[right]['cases'][name]['tokens']
            if a != b:
                mismatches[name] = first_mismatch(a, b)
        strict[f'{left}_vs_{right}'] = {'passed': not mismatches,
                                        'first_mismatch_by_case': mismatches}
    divergences, per_case = [], {}
    for case in fixture['cases']:
        name = case['name']
        plain = rows['plain-1']['cases'][name]['tokens']
        ember = rows['ember-load-1']['cases'][name]['tokens']
        exact = 0
        for request_id, (a, b) in enumerate(zip(plain, ember)):
            if a == b:
                exact += 1
                continue
            point = first_mismatch([a], [b])
            position = point['position']
            divergences.append({'case': name, 'request': request_id,
                'position': position, 'prefix_ids': case['prompts'][request_id]['input_ids'] + a[:position],
                'sglang_token': point['left_token'], 'ember_token': point['right_token']})
        per_case[name] = {'requests': len(plain), 'exact_requests': exact,
                          'different_requests': len(plain) - exact}
    strict_ok = all(v['passed'] for v in strict.values())
    status = 'failed_strict' if not strict_ok else (
        'needs_numeric_audit' if divergences else 'pass_internal')
    summary = {'status': status, 'strict': strict, 'cross_framework': per_case,
               'divergent_requests': len(divergences), 'fixture_sha256': fixture['sha256']}
    write(root / 'summary.json', summary)
    write(root / 'divergences.json', {'cases': divergences,
                                     'first_divergence_only': True})
    lines = ['# 三组吐词正确性汇总', '', f'状态：`{status}`', '',
             '| 场景 | 请求数 | Ember 与普通 SG 完全一致 | 首分叉请求数 |',
             '| --- | ---: | ---: | ---: |']
    for name, item in per_case.items():
        lines.append(f'| {name} | {item["requests"]} | {item["exact_requests"]} | '
                     f'{item["different_requests"]} |')
    lines += ['', '严格 SAVE/LOAD 与同引擎复现结果见 `summary.json`；'
              '首分叉相同前缀见 `divergences.json`。']
    (root / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'status': status, 'divergent_requests': len(divergences),
                      'summary': str(root / 'summary.json')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('prepare', 'run', 'analyze'):
        child = commands.add_parser(action)
        child.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = root_config(args.config)
    if args.action == 'prepare':
        prepare(cfg)
    elif args.action == 'run':
        run(cfg, args.config.resolve())
    else:
        analyze(cfg)


if __name__ == '__main__':
    main()
