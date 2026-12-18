"""Numerical, layout and integrity checks for native low-bit execution."""
from types import SimpleNamespace
from dataclasses import asdict
import json

import torch
import pytest
from safetensors.torch import save_file, load_file

from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.models.qwen3_tp import load_qwen3_tp
from ember.models.weight_only import unpack, WeightOnlyLinear
from ember.weights.quantize import prepare, quantize, unpack_external
from tests.test_lora import logits
from tests.test_weight_index import verify


def model_dir(root, cfg=None):
    root.mkdir()
    cfg = cfg or Qwen3Config(64, 64, 128, 2, 8, 4, 8, 1e-6, 10000., False, False)
    m = Qwen3ForCausalLM(cfg)
    (root/'config.json').write_text(json.dumps(dict(model_type='qwen3', **asdict(cfg))))
    save_file({k: v.detach().bfloat16() for k, v in m.named_parameters()}, root/'model.safetensors')
    return root


@pytest.mark.parametrize('kind', ['int4', 'int8', 'fp8'])
def test_projection_model_and_shards(tmp_path, kind):
    base = model_dir(tmp_path/'source')
    out = tmp_path/'q'
    info = prepare(base, out, kind, group=16)
    originals = load_file(base/'model.safetensors')
    assert info['bytes'] < sum(t.nbytes for t in originals.values())
    ref = Qwen3ForCausalLM(Qwen3Config.from_directory(base))
    q = load_file(next(out.glob('*.safetensors')))
    for key, weight in list(originals.items()):
        if not key.endswith('_proj.weight'):
            continue
        scales = q[key.replace('.weight', '.scales')].float().repeat_interleave(16, 1)
        code = q[key]
        if kind == 'int4':
            v = torch.empty_like(weight, dtype=torch.float32)
            v[:, ::2] = (code % 16).float() - 8
            v[:, 1::2] = (code // 16).float() - 8
        elif kind == 'fp8':
            v = code.view(torch.float8_e4m3fn).float()
        else:
            v = code.float() - 128
        originals[key] = v * scales
        assert (originals[key] - weight.float()).abs().mean() < .008
    ref.load_state_dict(originals)
    local = SimpleNamespace(world_size=1, rank=0)
    model = load_qwen3_tp(out, local, device='cpu', dtype=torch.float32)
    assert model.model.layers[0].self_attn.qkv_proj.weight.dtype == torch.uint8
    torch.testing.assert_close(logits(model), logits(ref), rtol=1e-5, atol=1e-5)
    for rank in (0, 1):
        tp = SimpleNamespace(world_size=2, rank=rank, all_reduce=lambda x:x)
        m = load_qwen3_tp(out, tp, device='cpu', dtype=torch.bfloat16)
        for block in m.model.layers:
            assert isinstance(block.mlp.down_proj, WeightOnlyLinear)
        down = m.model.layers[0].mlp.down_proj
        expected = originals['model.layers.0.mlp.down_proj.weight'].chunk(2, 1)[rank]
        torch.testing.assert_close(unpack(down.weight, down.scales, None, kind, 16, torch.float32), expected)
        verify(out, m, tp)


def packed(t):
    return (t.int().reshape(t.size(0), -1, 8) << (torch.arange(8) * 4)).sum(-1).int()


@pytest.mark.parametrize('kind,v2', [('awq', False), ('gptq', False), ('gptq', True)])
def test_import_external(kind, v2):
    logical = torch.randint(16, (16, 32))
    zeros = torch.randint(1, 16, (16, 4))
    scales = torch.rand(4, 16).bfloat16()
    if kind == 'awq':
        def pack(x):
            return packed(x.t().reshape(-1, 8)[:, [0,2,4,6,1,3,5,7]].reshape(x.size(1), -1))
        qw, qz = pack(logical), pack(zeros)
    else:
        qw, qz = packed(logical).t(), packed((zeros - int(not v2)).t())
    p = unpack_external(qw, qz, scales, kind, 8, v2=v2)
    w = unpack(p['weight'], p['scales'], p['zeros'], kind, 8, torch.float32)
    torch.testing.assert_close(w, (logical - zeros.repeat_interleave(8, 1)) * scales.t().float().repeat_interleave(8, 1))
    with pytest.raises(ValueError, match='sequential'):
        unpack_external(qw, qz, scales, kind, 8, g_idx=torch.ones(32, dtype=torch.long))


def test_fp8_meta_build_is_device_independent(monkeypatch):
    from torch import nn
    def unexpected(*args, **kwargs):
        pytest.fail('FP8 meta construction touched the GPU')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', unexpected)
    monkeypatch.setattr(torch.cuda, 'is_available', unexpected)
    layer = WeightOnlyLinear(nn.Linear(128, 64, device='meta'), dict(format='fp8', group_size=128))
    assert layer.weight.dtype == torch.uint8 and not layer.fused


def test_invalid_group_and_empty_rows():
    for kind in ('int4','fp8','int8'):
        p = quantize(torch.zeros(3, 32), kind, 16)
        assert not unpack(p['weight'], p['scales'], None, kind, 16, torch.float32).any()
    with pytest.raises(ValueError, match='group'):
        quantize(torch.ones(32, 31), 'int4', 16)


@pytest.mark.parametrize('kind', ['awq', 'gptq'])
def test_external_checkpoint_to_decoder(tmp_path, kind):
    base = model_dir(tmp_path/'base')
    cfg = json.loads((base/'config.json').read_bytes())
    cfg['quantization_config'] = dict(quant_method=kind, bits=4, group_size=16)
    (base/'config.json').write_text(json.dumps(cfg))
    ref_params = load_file(base/'model.safetensors')
    encoded = {}
    for key, weight in list(ref_params.items()):
        if not key.endswith('_proj.weight'):
            encoded[key] = weight.clone()
            continue
        stem = key.removesuffix('weight')
        rows, cols = weight.shape
        raw = torch.randint(16, (rows, cols))
        zeros = torch.randint(1, 16, (rows, cols//16))
        scales = torch.full((cols//16, rows), .0078125, dtype=torch.bfloat16)
        if kind == 'awq':
            def order(x):
                return packed(x.t().reshape(-1, 8)[:, [0,2,4,6,1,3,5,7]].reshape(x.shape[1],-1))
            encoded[stem+'qweight'], encoded[stem+'qzeros'] = order(raw), order(zeros)
        else:
            encoded[stem+'qweight'] = packed(raw).t().contiguous()
            encoded[stem+'qzeros'] = packed((zeros-1).t())
            encoded[stem+'g_idx'] = torch.arange(cols).int() // 16
        encoded[stem+'scales'] = scales
        ref_params[key] = (raw - zeros.repeat_interleave(16,1)).float() * .0078125
    save_file(encoded, base/'packed.safetensors')
    (base/'model.safetensors').unlink()
    prepare(base, tmp_path/'out', kind)
    ref = Qwen3ForCausalLM(Qwen3Config(64,64,128,2,8,4,8,1e-6,10000.,False,False))
    ref.load_state_dict(ref_params)
    model = load_qwen3_tp(tmp_path/'out', SimpleNamespace(rank=0,world_size=1),
                          device='cpu', dtype=torch.float32)
    torch.testing.assert_close(logits(model), logits(ref), rtol=1e-5, atol=1e-5)
