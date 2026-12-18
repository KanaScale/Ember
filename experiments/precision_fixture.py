"""Full-decoder AWQ GEMM / GPTQ layout fixtures, not algorithm calibration."""
import hashlib
import json
from pathlib import Path
import sys

import torch

from ember.weights.prepare import Writer, read, sources
from ember.weights.quantize import prepare, PROJECTION


def pack(values, order):
    x = values.reshape(*values.shape[:-1], -1, 8)
    words = x[..., order[0]].int()
    for i, index in enumerate(order[1:], 1):
        words.bitwise_or_(x[..., index].int() << (4*i))
    return words


def encode(weight, group):
    x = weight.float().reshape(weight.size(0), -1, group)
    lo, hi = torch.aminmax(x, dim=-1)
    scale = ((hi.clamp_min(0) - lo.clamp_max(0)) / 15).bfloat16()
    scale.masked_fill_(scale == 0, 1)
    zero = (-lo / scale.float()).round_().clamp_(1, 15).byte()
    x.div_(scale.float().unsqueeze(-1)).round_().add_(zero.unsqueeze(-1))
    return x.clamp_(0, 15).flatten(1).byte(), scale, zero


def digest(x):
    return hashlib.sha256(memoryview(x.contiguous().view(torch.uint8).numpy())).hexdigest()


def make(base, out, group=128):
    files = sources(base)
    cfg = json.loads((base/'config.json').read_bytes())
    writers = {k: Writer(base, out/(k+'-source')) for k in ('awq', 'gptq')}
    expected = {}
    for key in sorted(files):
        weight = read(files, key)
        stem = key.removesuffix('.weight')
        if not key.endswith('.weight') or not PROJECTION.fullmatch(stem):
            for writer in writers.values():
                writer.add(key, weight)
            expected[key] = digest(weight)
            continue
        q, s, z = encode(weight, group)
        expected[key] = digest(q[:, ::2] + q[:, 1::2] * 16)
        expected[stem+'.zeros'] = digest(z)
        expected[stem+'.scales'] = digest(s)
        order = (0, 2, 4, 6, 1, 3, 5, 7)
        writers['awq'].add(stem+'.qweight', pack(q.t().contiguous(), order))
        writers['awq'].add(stem+'.qzeros', pack(z.t().contiguous(), order))
        writers['gptq'].add(stem+'.qweight', pack(q, range(8)).t())
        writers['gptq'].add(stem+'.qzeros', pack((z-1).t().contiguous(), range(8)))
        writers['gptq'].add(stem+'.g_idx', torch.arange(q.size(1), dtype=torch.int32) // group)
        for writer in writers.values():
            writer.add(stem+'.scales', s.t())
    for kind, writer in writers.items():
        quant = dict(quant_method=kind, group_size=group, bits=4, desc_act=False)
        quant.update({'version': 'gemm'} if kind == 'awq' else {'checkpoint_format': 'gptq'})
        writer.finish(dict(cfg, quantization_config=quant))
    (out/'encoded.json').write_text(json.dumps(expected, sort_keys=True))
    print('prepared', len(expected), flush=True)


def convert(kind, out):
    info = prepare(out/(kind+'-source'), out/kind, kind)
    expected = json.loads((out/'encoded.json').read_bytes())
    files = sources(out/kind)
    assert files.keys() == expected.keys()
    for key, checksum in expected.items():
        assert digest(read(files, key)) == checksum, key
    print(kind, info, 'all tensors match', flush=True)


if __name__ == '__main__':
    base, out = map(Path, sys.argv[1:])
    make(base, out)
    for kind in ('awq', 'gptq'):
        convert(kind, out)
