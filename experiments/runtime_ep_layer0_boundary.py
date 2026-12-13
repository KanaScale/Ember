"""Compare HF and Ember layer-0 boundaries on one fixed Qwen3 MoE context."""
import json
import os
from pathlib import Path
import sys

from runtime_ep_cute_cache_acceptance import MODEL, PYTHON, allocation, environment

ROOT = Path('/home/kanascale/Ember')
OUT = ROOT / 'experiments/runs/ep-layer0-boundary-20261211'
BASE = ROOT / 'experiments/runs/ep-real-qwen3-30b-a3b-20261211'
ARCHIVE = ROOT / 'experiments/runs/ep-fused-qwen3-30b-a3b-20261211/archive-ep4-fused'

if sys.argv[1:] != ['child']:
    allocation()
    env = environment()
    env.pop('CUTE_DSL_CACHE_DIR', None)
    env['EMBER_EP_EAGER_PREFILL'] = '1'
    env['EMBER_EP_LAYER_DUMP'] = str(OUT / 'ember.pt')
    os.execve(PYTHON, [PYTHON, __file__, 'child'], env)

import torch
from transformers import AutoModelForCausalLM
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


reference = json.loads((BASE / 'hf_reference.json').read_text())
context = reference['prompt_ids'] + reference['generated_ids'][:13]
config = ParallelConfig(model=str(MODEL), world_size=4, attention_tp_size=1,
                  mode='load', archive=str(ARCHIVE), max_batch=4,
                  max_context=4096, block_size=16, num_blocks=1025,
                  prefill_chunk_size=128, dtype='bfloat16',
                  attention='flashinfer', timeout=1200,
                  overlap_weight_loading=True, ep_fused_moe=True)
engine = DistributedEngine(config, log_dir=OUT / 'workers')
try:
    replies = engine.teacher_logits(context, prefill_chunk_size=128)
    ember_top1 = max(range(len(replies[0]['logits'])), key=replies[0]['logits'].__getitem__)
finally:
    engine.close()

ember = torch.load(OUT / 'ember.pt', map_location='cpu', weights_only=True)
hf = {}
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, local_files_only=True,
    trust_remote_code=False, low_cpu_mem_usage=False).to('cuda').eval()
layer = model.model.layers[0]


def flatten(value):
    if isinstance(value, tuple):
        value = value[0]
    return value.reshape(-1, value.shape[-1]).detach().cpu()


hooks = []
hooks.append(layer.register_forward_pre_hook(
    lambda module, args: hf.update(input=flatten(args[0]))))
hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(
    lambda module, args: hf.update(attention_residual=flatten(args[0]))))
for name, module in (('attention_input', layer.input_layernorm),
                     ('attention_output', layer.self_attn),
                     ('mlp_input', layer.post_attention_layernorm),
                     ('mlp_output', layer.mlp), ('output', layer)):
    hooks.append(module.register_forward_hook(
        lambda module, args, value, name=name: hf.update({name: flatten(value)})))
with torch.inference_mode():
    model(input_ids=torch.tensor([context], device='cuda'), use_cache=False)
for hook in hooks:
    hook.remove()
with torch.inference_mode():
    hf_same_mlp = layer.mlp(ember['mlp_input'].to('cuda').unsqueeze(0))
hf['mlp_on_ember_input'] = flatten(hf_same_mlp)


def compare(actual, expected):
    diff = actual.float() - expected.float()
    norm = expected.float().square().mean().sqrt()
    return {'relative_rmse': (diff.square().mean().sqrt() / norm).item(),
            'max_abs': diff.abs().max().item(),
            'exact_fraction': (actual == expected).float().mean().item()}


result = {'context_tokens': len(context), 'ember_top1': ember_top1,
          'boundaries': {name: compare(ember[name], hf[name]) for name in ember},
          'moe_same_input': compare(ember['mlp_output'], hf['mlp_on_ember_input'])}
OUT.mkdir(parents=True, exist_ok=True)
torch.save(hf, OUT / 'hf.pt')
(OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
