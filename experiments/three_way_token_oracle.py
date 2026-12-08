"""Bounded independent FP32 teacher-forced audit of first token divergences."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess

from three_way_metrics import allocation, environment, gpu_processes, stop_server, write
from three_way_token_correctness import root_config


PRIORITY = (
    'historical_25', 'english', 'math', 'code', 'chinese',
    'shared_prefix_c4_cold', 'unique_c64', 'context_4096',
    'mixed_c16', 'page_16', 'chunk_128', 'long_decode',
)


def worker(model_path, selected, output):
    import torch
    from transformers import AutoModelForCausalLM

    output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, local_files_only=True,
        attn_implementation='eager').eval()
    model.model.embed_tokens.to('cuda:0')
    model.model.rotary_emb.to('cuda:0')
    def move(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(x, device) for x in value)
        if isinstance(value, dict):
            return {key: move(item, device) for key, item in value.items()}
        return value
    for index, layer in enumerate(model.model.layers):
        device = f'cuda:{index * 4 // len(model.model.layers)}'
        layer.to(device)
        def hook(module, positional, kwargs, target=device):
            return move(positional, target), move(kwargs, target)
        layer.register_forward_pre_hook(hook, with_kwargs=True)
    model.model.norm.to('cuda:3')
    model.lm_head.to('cuda:3')
    results = []
    with torch.inference_mode():
        for case in selected:
            ids = case['prefix_ids']
            logits = model(torch.tensor([ids], device='cuda:0'), use_cache=False).logits[0, -1].float().cpu()
            scores, tokens = torch.topk(logits, 5)
            top = [{'token': int(token), 'logit': float(score)}
                   for score, token in zip(scores, tokens)]
            row = {'case': case['case'], 'request': case['request'],
                   'kind': case['kind'],
                   'position': case['position'], 'prefix_length': len(ids),
                   'sglang_token': case['sglang_token'], 'ember_token': case['ember_token'],
                   'fp32_top5': top, 'fp32_top2_margin': float(scores[0] - scores[1]),
                   'sglang_choice_logit': float(logits[case['sglang_token']]),
                   'ember_choice_logit': float(logits[case['ember_token']]),
                   'fp32_top1_matches_sglang': int(tokens[0]) == case['sglang_token'],
                   'fp32_top1_matches_ember': int(tokens[0]) == case['ember_token']}
            results.append(row)
            write(output / 'partial.json', {'cases': results, 'complete': False})
            print(json.dumps({'case': row['case'], 'request': row['request'],
                              'fp32_top2_margin': row['fp32_top2_margin']}), flush=True)
    write(output / 'result.json', {'cases': results, 'complete': True,
                                   'reference': 'Transformers FP32 eager, independent unsharded weights'})


def run(config_path, max_cases):
    cfg = root_config(config_path)
    root = Path(cfg['output'])
    divergence = json.loads((root / 'divergences.json').read_text())['cases']
    fixture = json.loads((root / 'fixture.json').read_text())
    plain = json.loads((root / 'runs/plain-1/summary.json').read_text())
    ember = json.loads((root / 'runs/ember-load-1/summary.json').read_text())
    controls = []
    for name in ('historical_25', 'english', 'math', 'code', 'chinese'):
        case = next(c for c in fixture['cases'] if c['name'] == name)
        controls.append({'kind': 'control', 'case': name, 'request': 0,
                         'position': 0, 'prefix_ids': case['prompts'][0]['input_ids'],
                         'sglang_token': plain['cases'][name]['tokens'][0][0],
                         'ember_token': ember['cases'][name]['tokens'][0][0]})
    first = {}
    for item in divergence:
        first.setdefault(item['case'], item)
    ordered = [first[name] for name in PRIORITY if name in first]
    ordered.extend(item for name, item in first.items() if name not in PRIORITY)
    selected = list(controls)
    seen = {tuple(case['prefix_ids']) for case in selected}
    selected_divergences = 0
    for item in ordered:
        if selected_divergences >= max_cases:
            break
        key = tuple(item['prefix_ids'])
        if key not in seen:
            selected.append({'kind': 'divergence', **item})
            seen.add(key)
            selected_divergences += 1
    output = root / 'fp32-oracle'
    if output.exists():
        raise FileExistsError(output)
    write(root / 'fp32-selected.json', {'cases': selected, 'selected': len(selected),
                                        'controls': len(controls),
                                        'selected_divergences': selected_divergences,
                                        'unselected_divergent_requests': sum(
                                            tuple(item['prefix_ids']) not in seen for item in divergence)})
    created_claims = []
    process = None
    try:
        state, lease = allocation(cfg, created_claims)
        write(root / 'fp32-scheduler-before.json', state)
        write(root / 'fp32-allocation.json', lease)
        if gpu_processes(cfg['gpus']):
            raise RuntimeError('GPU 4–7 already have compute processes')
        env = environment(cfg, 'ember')
        command = [cfg['ember_python'], str(Path(cfg['ember_source']) / 'experiments/three_way_token_oracle.py'),
                   '--worker', '--config', str(config_path), '--max-cases', str(max_cases)]
        write(root / 'fp32-command.json', {'command': command, 'pythonpath': env['PYTHONPATH']})
        with (root / 'fp32-oracle.log').open('w') as log:
            process = subprocess.Popen(command, cwd=cfg['ember_source'], env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise TimeoutError('FP32 audit exceeded 3600 seconds')
        if code:
            raise RuntimeError(f'FP32 oracle exited {code}; see fp32-oracle.log')
    finally:
        if process is not None:
            stop_server(process, cfg['gpus'])
        remaining = gpu_processes(cfg['gpus'])
        released = []
        if not remaining:
            for claim in created_claims:
                subprocess.run(['scheduler', 'claim', 'release', claim], check=True)
                released.append(claim)
        write(root / 'fp32-cleanup.json', {'created_claims': created_claims,
              'released_claims': released, 'reserves_cancelled': [],
              'gpu_processes': remaining})
        if remaining:
            raise RuntimeError('FP32 GPU processes remain; retain this task claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--max-cases', type=int, default=8)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_cases < 1:
        parser.error('--max-cases must be positive')
    if args.worker:
        cfg = root_config(args.config)
        selected = json.loads((Path(cfg['output']) / 'fp32-selected.json').read_text())['cases']
        worker(cfg['model'], selected, Path(cfg['output']) / 'fp32-oracle')
    else:
        run(args.config.resolve(), args.max_cases)


if __name__ == '__main__':
    main()
