"""One H20 EP local-expert MoE kernel diagnostic."""
import json
import time

import flashinfer
import torch
from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import interleave_up_gate_sm90


H, I, E, LOCAL, K, T = 2048, 768, 128, 32, 8, 4
torch.manual_seed(11)
torch.cuda.set_device(0)
x = torch.randn(T, H, device='cuda', dtype=torch.bfloat16)
w1 = (torch.randn(LOCAL, 2 * I, H, device='cuda', dtype=torch.bfloat16) * .02).contiguous()
w2 = (torch.randn(LOCAL, H, I, device='cuda', dtype=torch.bfloat16) * .02).contiguous()
ids = torch.randint(0, E, (T, K), device='cuda', dtype=torch.int32)
scales = torch.rand(T, K, device='cuda')
scales /= scales.sum(-1, keepdim=True)
local = ids.clamp(0, LOCAL - 1).reshape(-1).long()
local_scales = scales * (ids < LOCAL)


def baseline():
    routed = x.repeat_interleave(K, 0)
    gate, up = torch.bmm(w1.index_select(0, local), routed.unsqueeze(-1)).squeeze(-1).chunk(2, -1)
    hidden = (torch.nn.functional.silu(gate) * up).unsqueeze(-1)
    output = torch.bmm(w2.index_select(0, local), hidden).squeeze(-1)
    return (output.reshape(T, K, H) * local_scales.to(x.dtype).unsqueeze(-1)).sum(1)


began = time.perf_counter()
interleaved = interleave_up_gate_sm90(w1)
torch.cuda.synchronize()
repack = time.perf_counter() - began


def fused():
    return flashinfer.cute_dsl_fused_moe_bf16(
        x, ids, scales, interleaved, w2, num_experts=E, top_k=K,
        num_local_experts=LOCAL, local_expert_offset=0,
        use_fused_finalize=False)


baseline()
fused()
torch.cuda.synchronize()
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record(); b = baseline(); end.record(); end.synchronize(); baseline_ms = start.elapsed_time(end)
start.record(); f = fused(); end.record(); end.synchronize(); fused_ms = start.elapsed_time(end)
print(json.dumps(dict(repack_seconds=repack, repack_bytes=interleaved.numel() * interleaved.element_size(),
                      baseline_ms=baseline_ms, fused_ms=fused_ms,
                      max_abs=(b - f).abs().max().item(), mean_abs=(b - f).abs().float().mean().item(),
                      baseline_norm=b.float().norm().item(), fused_norm=f.float().norm().item())), flush=True)
