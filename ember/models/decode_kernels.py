"""Short-context decode kernels with only framework-owned, persistent inputs.

Q/K normalization, RoPE and paged KV writes share one launch. Attention reads
the scheduler's slot table directly: no per-step backend planning/workspace.
Prefill and longer contexts retain the existing backend.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(QKV, QW, KW, FREQ, POS, SLOT, Q, KEY, VALUE,
             HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
             EPS: tl.constexpr, STRIDE: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    is_q = head < HQ
    local_head = tl.where(is_q, head, head - HQ)
    x = tl.load(QKV + row * STRIDE + head * D + d).to(tl.float32)
    if is_q:
        weight = tl.load(QW + d).to(tl.float32)
    else:
        weight = tl.load(KW + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    # Preserve the existing BF16 boundary between RMSNorm and RoPE.
    z = (x * inv * weight).to(Q.dtype.element_ty).to(tl.float32)
    partner = tl.gather(z, (d + D // 2) % D, 0)
    phase = tl.load(POS + row).to(tl.float32) * tl.load(FREQ + d % (D // 2))
    rotated = z * tl.cos(phase) + tl.where(d < D // 2, -partner, partner) * tl.sin(phase)
    if is_q:
        tl.store(Q + (row * HQ + local_head) * D + d, rotated)
    else:
        slot = tl.load(SLOT + row)
        tl.store(KEY + (slot * HK + local_head) * D + d, rotated)
        v = tl.load(QKV + row * STRIDE + (HQ + HK + local_head) * D + d)
        tl.store(VALUE + (slot * HK + local_head) * D + d, v)


@triton.jit
def _attend(Q, KEY, VALUE, SLOTS, LENGTH, OUT,
            HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
            CONTEXT: tl.constexpr, C: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    kvhead = head // (HQ // HK)
    c, d = tl.arange(0, C), tl.arange(0, D)
    length = tl.load(LENGTH + row)
    active = (c < length) & (c < CONTEXT)
    slot = tl.load(SLOTS + row * CONTEXT + c, c < CONTEXT, 0)
    q = tl.load(Q + (row * HQ + head) * D + d).to(tl.float32)
    address = (slot[:, None] * HK + kvhead) * D + d[None, :]
    k = tl.load(KEY + address, active[:, None], 0).to(tl.float32)
    scores = tl.sum(k * q[None, :], 1) * (D ** -0.5)
    scores = tl.where(active, scores, -float('inf'))
    p = tl.exp(scores - tl.max(scores, 0))
    p = p / tl.sum(p, 0)
    v = tl.load(VALUE + address, active[:, None], 0).to(tl.float32)
    result = tl.sum(p[:, None] * v, 0)
    tl.store(OUT + (row * HQ + head) * D + d, result)


def short_decode(qkv, q_weight, k_weight, inv_freq, positions, slots, contexts,
                 lengths, key, value, num_heads, num_kv_heads, head_dim, eps):
    batch = qkv.shape[0]
    q = torch.empty((batch, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    output = torch.empty_like(q)
    _prepare[(batch, num_heads + num_kv_heads)](
        qkv, q_weight, k_weight, inv_freq, positions, slots, q, key, value,
        num_heads, num_kv_heads, head_dim, eps, qkv.stride(0), num_warps=4,
        enable_fp_fusion=False)
    _attend[(batch, num_heads)](
        q, key, value, contexts, lengths, output, num_heads, num_kv_heads, head_dim,
        contexts.shape[1], triton.next_power_of_2(contexts.shape[1]), num_warps=4)
    return output.reshape(batch, -1)
