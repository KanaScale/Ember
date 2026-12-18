"""Prepare Ember weight-only projection checkpoints, without touching the source."""
import argparse
import json
from pathlib import Path
import re

import torch

from .prepare import Writer, read, sources


PROJECTION = re.compile(r'model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)')
FORMATS = ('int8', 'int4', 'fp8', 'awq', 'gptq')


def pack4(codes):
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def quantize(weight, kind, group):
    """One scale per output row and input group, low nibble first."""
    rows, cols = weight.shape
    if kind not in ('int8', 'int4', 'fp8') or group < 1 or cols % group or (
            kind == 'int4' and group % 2):
        raise ValueError('unsupported format or unaligned quantization group')
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError('quantization requires finite floating point weights')
    limit = {'int4': 7, 'int8': 127, 'fp8': 448}[kind]
    x = weight.float().view(rows, -1, group)
    scale = (x.abs().amax(-1) / limit).to(torch.bfloat16)
    scale.masked_fill_(scale == 0, 1)
    normalized = (x / scale.float().unsqueeze(-1)).clamp_(-limit, limit).view(rows, cols)
    if kind == 'fp8':
        codes = normalized.to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        codes = (normalized.round_() + limit + 1).to(torch.uint8)
        if kind == 'int4':
            codes = pack4(codes)
    return {'weight': codes, 'scales': scale}


def _unpack32(words, awq):
    if words.dtype != torch.int32 or words.ndim != 2:
        raise ValueError('expected packed int32 matrix')
    offsets = (0, 4, 1, 5, 2, 6, 3, 7) if awq else range(8)
    return torch.stack([(words >> (4 * i)).to(torch.uint8) & 15 for i in offsets], -1).flatten(1)


def unpack_external(qweight, qzeros, scales, kind, group, *, v2=False, g_idx=None):
    """Normalize AWQ GEMM or sequential GPTQ 4-bit tensors. No requantization."""
    awq = kind == 'awq'
    codes = _unpack32(qweight, True).t() if awq else _unpack32(qweight.t(), False)
    zeros = _unpack32(qzeros, awq).t().contiguous()
    if not awq and not v2:
        zeros.add_(1)
    rows, cols = codes.shape
    if g_idx is not None and not torch.equal(g_idx, torch.arange(cols) // group):
        raise ValueError('non-sequential GPTQ groups are unsupported')
    if (cols % group or group % 2 or zeros.shape != (rows, cols // group)
            or scales.shape != (cols // group, rows) or not scales.is_floating_point()
            or not torch.isfinite(scales).all() or (scales < 0).any()):
        raise ValueError('invalid scale, zero point or group geometry')
    return dict(weight=pack4(codes), scales=scales.t().contiguous().to(torch.bfloat16), zeros=zeros)


def prepare(model, output, kind, group=128):
    root = Path(model)
    cfg = json.loads((root / 'config.json').read_bytes())
    from ember.models.adapter import dense_gqa
    if not dense_gqa(None,cfg['model_type']) or kind not in FORMATS:
        raise ValueError('expected a supported dense decoder and quantization format')
    external = kind in ('awq', 'gptq')
    old = cfg.get('quantization_config') or {}
    if external:
        if old.get('quant_method') != kind or old.get('bits') != 4 or old.get('desc_act'):
            raise ValueError('expected 4-bit sequential groups for this checkpoint')
        if kind == 'awq' and str(old.get('version', 'gemm')).lower() != 'gemm':
            raise ValueError('only AWQ GEMM layout is supported')
        layout = old.get('checkpoint_format', old.get('format', 'gptq'))
        if kind == 'gptq' and layout not in ('gptq', 'gptq_v2'):
            raise ValueError('unsupported GPTQ packing')
        group = old['group_size']
    elif old:
        raise ValueError('expected an unquantized checkpoint')
    if type(group) is not int or group <= 0:
        raise ValueError('positive quantization group required')
    files = sources(root)
    projections = {f'model.layers.{i}.{name}_proj' for i in range(cfg['num_hidden_layers'])
                   for name in ('self_attn.q', 'self_attn.k', 'self_attn.v', 'self_attn.o',
                                'mlp.gate', 'mlp.up', 'mlp.down')}
    kind_key = '.qweight' if external else '.weight'
    if any(p + kind_key not in files for p in projections):
        raise ValueError('missing decoder projection')
    writer = Writer(root, output)
    for key in sorted(files):
        stem, _, suffix = key.rpartition('.')
        if not PROJECTION.fullmatch(stem) or suffix == 'bias':
            writer.add(key, read(files, key))
            continue
        if stem not in projections:
            raise ValueError(f'unexpected projection {key}')
        if external and suffix in ('qzeros', 'scales', 'g_idx'):
            continue
        if not key.endswith(kind_key):
            raise ValueError(f'unexpected quantized tensor {key}')
        if external:
            def get(part):
                return read(files, stem + '.' + part)
            converted = unpack_external(get('qweight'), get('qzeros'), get('scales'), kind, group,
                                        v2=layout == 'gptq_v2',
                                        g_idx=get('g_idx') if stem + '.g_idx' in files else None)
        else:
            converted = quantize(read(files, key), kind, group)
        for part, value in converted.items():
            writer.add(stem + '.' + part, value)
    cfg['quantization_config'] = dict(quant_method='ember-weight-only-v1', format=kind, group_size=group)
    if cfg.get('ember_vision'):
        import shutil
        shutil.copytree(root / 'vision', writer.root / 'vision')
    return writer.finish(cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--format', dest='kind', choices=FORMATS, required=True)
    parser.add_argument('--group-size', type=int, default=128, dest='group')
    print(json.dumps(prepare(**vars(parser.parse_args()))))
