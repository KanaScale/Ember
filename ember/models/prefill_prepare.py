"""Q/K normalization, RoPE and strided KV writes in one prefill launch."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .residual_norm import cute_row_sum


@triton.jit
def _prepare(QKV, QW, KW, POS, SLOT, Q, KEY, VALUE,
             HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
             EPS: tl.constexpr, THETA: tl.constexpr, STRIDE: tl.constexpr,
             KEY_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr, KV_ONLY: tl.constexpr, EXACT_CUTE: tl.constexpr,
             PADDED: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)+(HQ if KV_ONLY else 0)
    d = tl.arange(0, D)
    is_q = head < HQ
    local_head = tl.where(is_q, head, head-HQ)
    x = tl.load(QKV+row*STRIDE+head*D+d).to(tl.float32)
    if is_q:
        weight = tl.load(QW+d).to(tl.float32)
    else:
        weight = tl.load(KW+d).to(tl.float32)
    if EXACT_CUTE:
        inv = tl.rsqrt(cute_row_sum(x*x,D)/D+EPS)
    else:
        inv = tl.rsqrt(tl.sum(x*x,0)/D+EPS)
    # Keep the BF16 norm-to-RoPE boundary used by the separate operators.
    z = (x*inv*weight).to(Q.dtype.element_ty).to(tl.float32)
    partner = tl.gather(z,(d+D//2)%D,0)
    frequency = libdevice.fast_powf(1.0/THETA,(2*(d%(D//2))).to(tl.float32)/D)
    phase = tl.load(POS+row).to(tl.float32)*frequency
    sine,cosine = libdevice.fast_sinf(phase),libdevice.fast_cosf(phase)
    if EXACT_CUTE:
        rotated = tl.fma(z,cosine,tl.where(d<D//2,-partner,partner)*sine)
    else:
        rotated = tl.fma(tl.where(d<D//2,-partner,partner),sine,z*cosine)
    if is_q:
        tl.store(Q+(row*HQ+local_head)*D+d,rotated)
    else:
        slot = tl.load(SLOT+row)
        # The packet's zeroed suffix owns no KV page. Keep all padded rows
        # out of the cache, including the reserved decode padding page.
        if PADDED:
            if slot == 0:
                return
        tl.store(KEY+slot*KEY_STRIDE+local_head*D+d,rotated)
        v = tl.load(QKV+row*STRIDE+(HQ+HK+local_head)*D+d)
        tl.store(VALUE+slot*VALUE_STRIDE+local_head*D+d,v)


def prepare_prefill(qkv, q_weight, k_weight, positions, slots, key, value,
                    num_heads, num_kv_heads, head_dim, eps, rope_theta, *, kv_only=False, exact_cute=False, padded=False):
    shape = (0,) if kv_only else (qkv.shape[0],num_heads,head_dim)
    q = torch.empty(shape,device=qkv.device,dtype=qkv.dtype)
    _prepare[(qkv.shape[0],num_kv_heads if kv_only else num_heads+num_kv_heads)](
        qkv,q_weight,k_weight,positions,slots,q,key,value,num_heads,num_kv_heads,
        head_dim,eps,rope_theta,qkv.stride(0),key.stride(0),value.stride(0),kv_only,exact_cute,padded,
        num_warps=4,enable_fp_fusion=False)
    return q
