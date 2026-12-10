"""Preparation and command planning; no network, model imports, or GPU access."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

AIPERF_VERSION = '0.14.0'
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    if integer and not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')


def validate(config):
    if config.get('schema_version') != 1 or config.get('client_version') != AIPERF_VERSION:
        raise ValueError(f'Expected schema 1 and AIPerf {AIPERF_VERSION}')
    if not config.get('model') or not config.get('tokenizer'):
        raise ValueError('model and tokenizer are required')
    if config.get('gpus') not in ([0, 1, 2, 3], [4, 5, 6, 7]):
        raise ValueError('Use one complete TP4 GPU group: 0-3 or 4-7')
    for name, target in config['targets'].items():
        if not re.fullmatch(r'[a-z][a-z0-9_-]*', name):
            raise ValueError('Invalid target name')
        url = urlsplit(target['url'])
        if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost') or url.path not in ('', '/') or url.query or url.fragment or url.username:
            raise ValueError('Use a same-host loopback base URL, without /v1 or credentials')
    names = set()
    for scenario in config['scenarios']:
        name = scenario['name']
        if not re.fullmatch(r'[a-z][a-z0-9_-]*', name) or name in names:
            raise ValueError('Scenario names must be unique safe path components')
        names.add(name)
        positive(scenario['requests'], 'requests', integer=True)
        if scenario['load'] == 'concurrency':
            positive(scenario['concurrency'], 'concurrency', integer=True)
            if 'request_rate' in scenario:
                raise ValueError('Concurrency and arrival-rate suites have separate semantics')
        elif scenario['load'] == 'rate':
            positive(scenario['request_rate'], 'request_rate')
            if 'concurrency' in scenario:
                raise ValueError('Do not silently throttle open-loop traffic with a concurrency cap')
            if scenario.get('arrival', 'poisson') not in ('constant', 'poisson'):
                raise ValueError('Unsupported arrival pattern')
        else:
            raise ValueError('Unknown load type')
        if scenario.get('cache') not in ('cold', 'full_prompt_warm'):
            raise ValueError('Cache policy must be explicit')
        if 'output_tokens' in scenario:
            positive(scenario['output_tokens'], 'output_tokens', integer=True)
    return config


def prepare(config_path, fixture_path, output, *, tokenizer=None):
    config = validate(read(config_path))
    fixture = read(fixture_path)
    cases = {case['name']: case for case in fixture['cases']}
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new preparation directory')
    # Validate every scenario before creating artifacts.
    for s in config['scenarios']:
        case = cases[s['case']]
        if not case['prompts']:
            raise ValueError('Empty workload')
        n = s.get('output_tokens', case['output_tokens'])
        for prompt in case['prompts']:
            if not isinstance(prompt['text'], str) or not prompt['text'] or not prompt['input_ids']:
                raise ValueError('Fixture must contain text and audited input token IDs')
            if len(prompt['input_ids']) + n > config['max_context']:
                raise ValueError('Scenario exceeds model context')
    output.mkdir(parents=True)
    write(output / 'suite.json', config)
    manifest = {'schema_version': 1, 'fixture_sha256': digest(fixture_path),
                'suite_sha256': digest(output / 'suite.json'), 'scenarios': {}}
    for s in config['scenarios']:
        case = cases[s['case']]
        prompts = case['prompts']
        if s['requests'] > len(prompts):
            if s['cache'] != 'cold':
                raise ValueError('Repeated warm requests need an explicit prepared workload')
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(config['tokenizer'], local_files_only=True)
            # Give each sustained-arrival request a distinct beginning. Preserve
            # the length mix, not the original shared-prefix cache experiment.
            expanded = []
            for i in range(s['requests']):
                source = prompts[i % len(prompts)]
                length = len(source['input_ids'])
                text = f'Request {i:08d}. ' + source['text'] * 3
                ids = tokenizer.encode(text, add_special_tokens=True)[:length]
                text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if tokenizer.encode(text, add_special_tokens=True) != ids or len(ids) != length:
                    raise ValueError('Expanded prompt failed exact token round-trip')
                expanded.append({'text': text, 'input_ids': ids})
            if len({p['text'] for p in expanded}) != len(expanded):
                raise ValueError('Expanded dataset contains repeated prompts')
            prompts = expanded
        path = output / (s['name'] + '.jsonl')
        # The same file and seed are passed to every backend; do not synthesize
        # fresh random prompts separately for each framework.
        path.write_text(''.join(json.dumps({'texts': [p['text']]}, ensure_ascii=False) + '\n'
                                for p in prompts), encoding='utf-8')
        manifest['scenarios'][s['name']] = {
            'dataset': path.name, 'sha256': digest(path), 'rows': len(prompts),
            'input_lengths': [len(p['input_ids']) for p in prompts],
            'output_tokens': s.get('output_tokens', case['output_tokens']),
            'cache': s['cache'], 'load': s['load'],
            'input_ids_sha256': hashlib.sha256(json.dumps([p['input_ids'] for p in prompts]).encode()).hexdigest()}
    write(output / 'manifest.json', manifest)
    return manifest


def load_prepared(directory):
    directory = Path(directory)
    manifest = read(directory / 'manifest.json')
    if digest(directory / 'suite.json') != manifest['suite_sha256']:
        raise ValueError('Prepared suite has changed; prepare a new directory')
    config = validate(read(directory / 'suite.json'))
    for entry in manifest['scenarios'].values():
        if digest(directory / entry['dataset']) != entry['sha256']:
            raise ValueError('Prepared dataset has changed')
    return config, manifest


def plan(directory, target_name, scenario_name, output, executable='aiperf'):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    config, manifest = load_prepared(directory)
    target = config['targets'][target_name]
    scenario = next(s for s in config['scenarios'] if s['name'] == scenario_name)
    dataset = manifest['scenarios'][scenario_name]
    base = [str(executable), 'profile', '--model', config['model'],
            '--url', target['url'], '--endpoint-type', 'completions',
            '--endpoint', '/v1/completions', '--streaming',
            '--tokenizer', config['tokenizer'], '--input-file', str(directory / dataset['dataset']),
            '--custom-dataset-type', 'single_turn', '--dataset-sampling-strategy', 'sequential',
            '--ui', 'none', '--no-gpu-telemetry', '--no-server-metrics',
            '--request-timeout-seconds', '120',
            '--output-tokens-mean', str(dataset['output_tokens']), '--output-tokens-stddev', '0',
            '--extra-inputs', json.dumps({'temperature': 0, 'ignore_eos': True,
                                         'stream_options': {'include_usage': True}}),
            '--random-seed', str(config.get('seed', 20261208)), '--profile-export-level', 'raw']
    stages = []
    if scenario['cache'] == 'full_prompt_warm':
        stages.append({'name': 'warmup', 'command': base + ['--request-count', str(dataset['rows']),
                       '--concurrency', '1', '--artifact-dir', str(output / 'warmup')]})
    command = base + ['--request-count', str(scenario['requests']), '--artifact-dir', str(output / 'measure')]
    if scenario['load'] == 'concurrency':
        command += ['--concurrency', str(scenario['concurrency'])]
    else:
        command += ['--request-rate', str(scenario['request_rate']),
                    '--request-rate-mode', scenario.get('arrival', 'poisson')]
    stages.append({'name': 'measure', 'command': command})
    return {'schema_version': 1, 'client_version': AIPERF_VERSION, 'target': target_name,
            'framework': target['framework'], 'scenario': scenario_name, 'model': config['model'],
            'gpus': config['gpus'], 'url': target['url'], 'cache': scenario['cache'],
            'suite_sha256': manifest['suite_sha256'], 'dataset': dataset,
            'dataset_path': str(directory / dataset['dataset']),
            'expected_requests': scenario['requests'], 'load': scenario,
            'slo_ms': config.get('slo_ms', {}), 'stages': stages}
