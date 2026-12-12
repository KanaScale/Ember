"""Compare first-layer local EP arithmetic against the Transformers BF16 MoE."""
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '4'
os.environ['CUTE_DSL_CACHE_DIR'] = '/data/nvme2/kanascale/cache/cute-dsl-ep'

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from flashinfer import cute_dsl_fused_moe_bf16
from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import interleave_up_gate_sm90

MODEL = Path('/home/kanascale/models/Qwen3-30B-A3B')
OUT = Path('/home/kanascale/Ember/experiments/runs/ep-numeric-probe-20261211')
LOCAL = 32
TOP_K = 8
PROMPT = 'What is expert parallelism in one sentence?'


def compare(actual, expected):
    diff = actual.float() - expected.float()
    norm = expected.float().square().mean().sqrt()
    return {'max_abs': diff.abs().max().item(),
            'relative_rmse': (diff.square().mean().sqrt() / norm).item(),
            'exact_fraction': (actual == expected).float().mean().item()}


def case(tokens, gate, w1, w2, packed):
    probs = F.softmax(F.linear(tokens, gate).float(), dim=-1)
    scores, ids = probs.topk(TOP_K, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    weights = scores.to(tokens.dtype)
    hf = torch.zeros_like(tokens)
    for expert in range(LOCAL):
        token_index, position = torch.where(ids == expert)
        if not token_index.numel():
            continue
        x = tokens[token_index]
        g, u = F.linear(x, w1[expert]).chunk(2, -1)
        output = F.linear(F.silu(g) * u, w2[expert])
        hf.index_add_(0, token_index, output * weights[token_index, position, None])

    local = ids.clamp(0, LOCAL - 1).reshape(-1).long()
    x = tokens.repeat_interleave(TOP_K, 0)
    g, u = torch.bmm(w1.index_select(0, local), x.unsqueeze(-1)).squeeze(-1).chunk(2, -1)
    output = torch.bmm(w2.index_select(0, local), (F.silu(g) * u).unsqueeze(-1)).squeeze(-1)
    masked = weights * (ids < LOCAL)
    base = (output.reshape(-1, TOP_K, tokens.shape[-1]) * masked.unsqueeze(-1)).sum(dim=1)

    inter = w2.shape[-1]
    layout = packed.view(LOCAL, inter // 32, 2, 32, tokens.shape[-1])
    gate_w = layout[:, :, 1].reshape(LOCAL, inter, tokens.shape[-1])
    up_w = layout[:, :, 0].reshape(LOCAL, inter, tokens.shape[-1])
    split_gate = torch.bmm(gate_w.index_select(0, local), x.unsqueeze(-1)).squeeze(-1)
    split_up = torch.bmm(up_w.index_select(0, local), x.unsqueeze(-1)).squeeze(-1)
    split_output = torch.bmm(
        w2.index_select(0, local), (F.silu(split_gate) * split_up).unsqueeze(-1)).squeeze(-1)
    split = (split_output.reshape(-1, TOP_K, tokens.shape[-1])
             * masked.unsqueeze(-1)).sum(dim=1)

    args = dict(num_experts=128, top_k=TOP_K, num_local_experts=LOCAL,
                local_expert_offset=0, use_fused_finalize=False)
    fused = cute_dsl_fused_moe_bf16(tokens, ids.int(), scores, packed, w2, **args)
    fused_bf16_scores = cute_dsl_fused_moe_bf16(
        tokens, ids.int(), weights.float(), packed, w2, **args)
    atomic = cute_dsl_fused_moe_bf16(
        tokens, ids.int(), weights.float(), packed, w2,
        **(args | {'use_fused_finalize': True}))
    atomic_repeat = cute_dsl_fused_moe_bf16(
        tokens, ids.int(), weights.float(), packed, w2,
        **(args | {'use_fused_finalize': True}))
    return {'shape': list(tokens.shape), 'local_hits': int((ids < LOCAL).sum()),
            'base_vs_hf': compare(base, hf),
            'split_vs_hf': compare(split, hf),
            'split_vs_base': compare(split, base),
            'fused_vs_hf': compare(fused, hf),
            'fused_bf16_scores_vs_hf': compare(fused_bf16_scores, hf),
            'fused_bf16_scores_vs_fused': compare(fused_bf16_scores, fused),
            'atomic_vs_hf': compare(atomic, hf),
            'atomic_repeat': compare(atomic_repeat, atomic),
            'fused_vs_base': compare(fused, base)}


def main():
    from runtime_ep_cute_cache_acceptance import allocation
    allocation()
    torch.manual_seed(913)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, low_cpu_mem_usage=False).to('cuda').eval()
    captured = {}
    def capture(module, args):
        captured['x'] = args[0].reshape(-1, args[0].shape[-1]).detach().clone()
    layer = model.model.layers[0].mlp
    hook = layer.register_forward_pre_hook(capture)
    with torch.inference_mode():
        model(input_ids=tokenizer(PROMPT, return_tensors='pt').input_ids.to('cuda'),
              use_cache=False)
    hook.remove()
    gate = layer.gate.weight
    w1 = layer.experts.gate_up_proj[:LOCAL]
    w2 = layer.experts.down_proj[:LOCAL]
    packed = interleave_up_gate_sm90(w1)
    rows = []
    with torch.inference_mode():
        for x in (captured['x'][-1:], captured['x']):
            rows.append(case(x, gate, w1, w2, packed))
    torch.cuda.synchronize()
    OUT.mkdir(parents=True, exist_ok=True)
    result = {'model': str(MODEL), 'layer': 0, 'rank_local_experts': LOCAL,
              'prompt': PROMPT, 'rows': rows}
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
