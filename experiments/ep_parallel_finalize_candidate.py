"""Qualified EP4 decode: existing expert GEMMs and fixed-order parallel finalize."""
import torch
import triton
import triton.language as tl

@triton.jit
def _finalize(EXPANDED, MAPPING, SCALES, OUTPUT):
    token = tl.program_id(0)
    cols = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0, tl.float32)
    for k in tl.static_range(8):
        index = token * 8 + k
        valid = tl.load(MAPPING + index) >= 0
        value = tl.load(EXPANDED + index * 2048 + cols, mask=valid, other=0).to(tl.float32)
        scale = tl.load(SCALES + index)
        acc = tl.fma(value, scale, acc)
    tl.store(OUTPUT + token * 2048 + cols, acc)

def finalize(expanded, mapping, scores, output):
    _finalize[(4, 8)](expanded, mapping, scores, output, num_warps=4)

def decode_moe(x, ids, scores, w1, w2, *, offset, tactic):
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort
    from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import sm90_contiguous_gather_grouped_gemm_act_fusion
    from flashinfer.fused_moe.cute_dsl.sm90_contiguous_grouped_gemm_finalize_fusion import sm90_contiguous_grouped_gemm_finalize_fusion
    tile, (first_tile, swizzle), (second_tile, cluster, raster) = tactic
    experts, limits, mapping, inverse, _, active = moe_sort(
        ids, scores, num_experts=128, top_k=8, num_local_experts=32,
        local_expert_offset=offset, tile_tokens_dim=tile, enable_pdl=True)
    intermediate = torch.empty((experts.numel() * tile, 768), dtype=x.dtype, device=x.device)
    sm90_contiguous_gather_grouped_gemm_act_fusion(
        x, w1, experts, limits, inverse, active, out=intermediate,
        topk=8, permuted_m=intermediate.shape[0], tile_shape_mn=first_tile,
        cluster_shape_mn=(1, 1), swizzle_size=swizzle, enable_pdl=True)
    expanded = torch.empty((32, 2048), dtype=x.dtype, device=x.device)
    sm90_contiguous_grouped_gemm_finalize_fusion(
        intermediate, w2, experts, limits, inverse, active, scores, expanded,
        topk=8, use_fused_finalize=False, tile_shape_mn=second_tile,
        cluster_shape_mn=cluster, raster_along_m=raster, enable_pdl=True)
    output = torch.empty_like(x)
    finalize(expanded, mapping, scores, output)
    return output
