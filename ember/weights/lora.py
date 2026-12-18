"""Prepare projection-only PEFT LoRA on CPU and bind one adapter per replica.

The coordinator reads a small JSON plan. Only workers handling an adapter import
the tensor implementation. Graphs and base checkpoint files stay immutable.
"""
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from time import perf_counter

from .packed_weights import _source


FORMAT = 'ember-lora-v1'
FACTOR = re.compile(
    r'(?:base_model\.model\.)?(model\.layers\.\d+\.'
    r'(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj))\.lora_([AB])\.weight'
)


def _settings(directory):
    cfg = json.loads((directory / 'adapter_config.json').read_bytes())
    if cfg.get('peft_type') != 'LORA' or cfg.get('bias', 'none') != 'none':
        raise ValueError('expected bias-free PEFT LoRA')
    for key in ('fan_in_fan_out', 'use_dora', 'lora_bias', 'modules_to_save', 'rank_pattern',
                'alpha_pattern', 'layer_replication', 'alora_invocation_tokens',
                'trainable_token_indices', 'target_parameters', 'use_qalora', 'use_bdlora'):
        if cfg.get(key):
            raise ValueError(f'unsupported LoRA option: {key}')
    rank, alpha = cfg['r'], float(cfg['lora_alpha'])
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha):
        raise ValueError('invalid LoRA rank or alpha')
    return rank, alpha / (math.sqrt(rank) if cfg.get('use_rslora') else rank)


def prepare(model, adapter, output):
    """Validate the trained factors once, without importing a decoder or PEFT."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    model, adapter, output = map(Path, (model, adapter, output))
    cfg = json.loads((model / 'config.json').read_bytes())
    quant = cfg.get('quantization_config')
    from ember.models.adapter import dense_operators
    if (dense_operators(None,cfg.get('model_type')).get('layout') not in ('dense-gqa-v1','routed-gqa-v1') or
            (quant and (quant.get('format')!='int8' or quant.get('quant_method')!='ember-weight-only-v1'))):
        raise ValueError('LoRA requires floating or Ember INT8 decoder projections')
    rank, scale = _settings(adapter)
    base = _source(model)
    factors = {}
    with safe_open(adapter / 'adapter_model.safetensors', framework='pt', device='cpu') as file:
        for key in file.keys():
            match = FACTOR.fullmatch(key)
            if not match:
                raise ValueError(f'unsupported LoRA tensor: {key}')
            target, part = match.groups()
            name = f'{target}.{part}'
            tensor = file.get_tensor(key)
            if (name in factors or tensor.ndim != 2 or tensor.dtype not in
                    (torch.float16, torch.bfloat16, torch.float32) or not torch.isfinite(tensor).all()):
                raise ValueError(f'invalid LoRA factor: {key}')
            factors[name] = tensor
    targets = {key[:-2] for key in factors}
    if not targets or len(factors) != 2 * len(targets):
        raise ValueError('expected A and B for every LoRA projection')
    # Preserve the checkpoint file for exact removal, including split checkpoints.
    slices = {}
    for file, _, _ in base['shards']:
        with safe_open(model / file, framework='pt', device='cpu') as source:
            for key in source.keys():
                target = key.removesuffix('.weight')
                if target not in targets or key != target + '.weight':
                    continue
                view = source.get_slice(key)
                rows, cols = view.get_shape()
                if (key in slices or view.get_dtype() not in (('U8',) if quant else ('F16', 'BF16', 'F32')) or
                        factors[target + '.A'].shape != (rank, cols) or
                        factors[target + '.B'].shape != (rows, rank)):
                    raise ValueError(f'LoRA projection shape or type mismatch: {key}')
                slices[key] = [file, rows, cols]
    if len(slices) != len(targets):
        raise ValueError('missing LoRA projection in base checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    weights = output / 'factors.safetensors'
    save_file(factors, weights)
    with weights.open('rb') as stream:
        checksum = file_digest(stream, 'sha256').hexdigest()
    plan = dict(format=FORMAT, base=base, rank=rank, scale=scale, slices=slices, factors=checksum)
    if quant:
        plan['base_format'] = 'int8'
    (output / 'plan.json').write_text(json.dumps(plan, sort_keys=True), encoding='utf-8')
    return dict(projections=len(slices), rank=rank, factor_bytes=weights.stat().st_size)


def open_plan(model, directory):
    """Deployment data only. Never put adapter contents in the graph identity."""
    root = Path(directory).resolve()
    data = (root / 'plan.json').read_bytes()
    plan = json.loads(data)
    if plan.get('format') != FORMAT or plan.get('base') != _source(model):
        raise ValueError('LoRA plan differs from the base checkpoint')
    return dict(plan, path=str(root), digest=sha256(data).hexdigest())


def _read(plan):
    """Use file-backed CPU tensors. No extra private copy of the adapter per rank."""
    from safetensors.torch import load_file
    started = perf_counter()
    path = Path(plan['path']) / 'factors.safetensors'
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != plan['factors']:
            raise ValueError('LoRA factors checksum mismatch')
        factors = load_file(str(path), device='cpu')
    return factors, perf_counter() - started


def prefetch(plan):
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1, thread_name_prefix='ember-lora')
    future = pool.submit(_read, plan)
    pool.shutdown(wait=False)
    return future


def _views(model, config, rank, plan):
    from .projection import packed_parameter, shard_bounds

    params = model.weights if getattr(model, 'from_image', False) else dict(model.named_parameters())
    width = config.attention_tp_size or config.world_size
    files = {s[0] for s in plan['base']['shards']}
    for name, (file, rows, cols) in plan['slices'].items():
        key = name.removesuffix('.weight')
        if file not in files or not FACTOR.fullmatch(key + '.lora_A.weight'):
            raise ValueError(f'invalid LoRA target: {name}')
        indices = shard_bounds(name, (rows, cols), rank % width, width, model.config)
        dst, region = packed_parameter(name, model.config) if config.optimized else (name, slice(None))
        view = params[dst][region]
        expected = tuple(len(range(*s.indices(n))) for s, n in zip(indices, (rows, cols)))
        if view.shape != expected:
            raise ValueError(f'LoRA local view mismatch: {name}')
        yield name, file, indices, view


def _merge(view, a, b, scale):
    # Bound temporary FP32 storage even for large down projections. Preserve every
    # storage address, including the single root shared by both image streams.
    import torch
    a = a.to(device=view.device, dtype=torch.float32).contiguous()
    b = b.to(device=view.device, dtype=a.dtype)
    for dst, left in zip(view.split(256), b.split(256)):
        tile = dst.float()
        tile.addmm_(left, a, alpha=scale)
        if tile is not dst:
            dst.copy_(tile)


def activate(model, config, rank, plan, *, prepared=None):
    if plan and plan.get('base_format'):
        raise ValueError('quantized LoRA requires request-scoped routing')
    """Caller owns an idle replica and fences service streams before mutation."""
    import torch
    from safetensors import safe_open

    started = perf_counter()
    old = getattr(model, '_active_lora', None)
    changed = 0
    views = []
    device = None
    preparation = wait = 0.
    if plan:
        factors, preparation = prepared.result() if prepared is not None else _read(plan)
        wait = perf_counter() - started
        views = list(_views(model, config, rank, plan))
    with torch.no_grad():
        if old:
            # Never subtract rounded updates or retain a second copy of the base.
            from itertools import groupby
            if _source(config.model) != old['base']:
                raise ValueError('base checkpoint changed during LoRA activation')
            rows = sorted(_views(model, config, rank, old), key=lambda item: item[1])
            for file, entries in groupby(rows, key=lambda item: item[1]):
                with safe_open(Path(config.model) / file, framework='pt', device='cpu') as source:
                    for name, _, indices, view in entries:
                        view.copy_(source.get_slice(name)[indices])
                        device = view.device
                        changed += view.nbytes
        if plan:
            for name, _, (row, col), view in views:
                key = name.removesuffix('.weight')
                _merge(view, factors[key + '.A'][:, col], factors[key + '.B'][row, :], plan['scale'])
                device = view.device
                changed += view.nbytes
    if device is not None and device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()
    model._active_lora = plan
    return dict(digest=plan['digest'] if plan else None, projections=len(views) if plan else 0,
                bytes_written=changed, prepare_seconds=preparation, wait_seconds=wait,
                seconds=perf_counter() - started)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prepare a local LoRA deployment directory on CPU.')
    for name in ('model', 'adapter', 'output'):
        parser.add_argument('--' + name, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
