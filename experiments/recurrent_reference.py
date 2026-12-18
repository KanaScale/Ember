"""CPU numerical check. Only this experiment imports the reference decoder."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers import DynamicCache, __version__
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5TextConfig

from ember.cache.recurrent import RecurrentPlan, RecurrentState
from ember.models.gated_delta import GatedDelta


@torch.inference_mode()
def verify(directory, layer_file):
    raw = json.loads((directory/'config.json').read_text())['text_config']
    config = Qwen3_5TextConfig(**raw)
    layer = Qwen3_5GatedDeltaNet(config, 0).eval().float()
    if layer_file:
        tensors = load_file(layer_file)
    else:
        from safetensors import safe_open
        prefix = 'model.language_model.layers.0.linear_attn.'
        index = json.loads((directory/'model.safetensors.index.json').read_text())['weight_map']
        with safe_open(directory/index[prefix+'A_log'], framework='pt') as shard:
            tensors = {k: shard.get_tensor(prefix+k) for k in layer.state_dict()}
    digest = hashlib.sha256()
    for name, t in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(t.view(torch.uint8).numpy().tobytes())
    weights = {k: v.float() for k, v in tensors.items()}
    layer.load_state_dict(weights, strict=True)
    plan = RecurrentPlan.from_config(raw, 1, dtype='float32')
    op = GatedDelta(plan, weights, raw['rms_norm_eps'])
    x = torch.randn(13, raw['hidden_size'], generator=torch.Generator().manual_seed(37))
    cache = DynamicCache(config=config)
    expected = layer(x[None], cache=cache)[0]
    matrix = cache.layers[0].recurrent_states[0][0]
    history = cache.layers[0].conv_states[0][0, :, 1-plan.kernel:]
    result = dict(model='Qwen/Qwen3.5-0.8B', layer=0, device='cpu', dtype='float32', seed=37,
                  weights_sha256=digest.hexdigest(), transformers=__version__, torch=torch.__version__)
    state = RecurrentState(replace(plan, layers=(0,)), 'cpu')
    for mode, chunks in [('whole', [13]), ('chunked', [2, 6, 4, 1]), ('steps', [1]*13)]:
        state.acquire(mode)
        parts = [state.update(mode, state.position[mode], 0, op, z) for z in x.split(chunks)]
        result[mode] = {}
        for name, got, ref in [('output', torch.cat(parts), expected), ('matrix', state.matrix[0, 0], matrix),
                               ('history', state.history[0, 0], history)]:
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-4)
            result[mode][name+'_max_abs'] = (got-ref).abs().max().item()
        state.release(mode)
    return result


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else None), indent=2))
