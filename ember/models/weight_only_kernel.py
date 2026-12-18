"""Grouped weight-only GEMM. Static tile choices, deterministic split-K reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, W, S, Z, Y, M, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
            BYTE: tl.constexpr, FP8: tl.constexpr, ASYM: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            BK: tl.constexpr, SPLIT: tl.constexpr):
    partial = tl.program_id(1)
    pid = tl.program_id(0)
    rows = pid // tl.cdiv(N, BN) * BM + tl.arange(0, BM)
    cols = pid % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(partial * BK, K, SPLIT * BK):
        k = i + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, other=0.)
        where = cols * (K // GROUP) + i // GROUP
        scale = tl.load(S + where, cols < N, other=0.)
        if BYTE:
            w = tl.load(W + cols[:, None] * K + k[None, :], cols[:, None] < N, other=0)
            if FP8:
                decoded = w.to(tl.float8e4nv, bitcast=True).to(tl.float16).to(tl.float32)
            else:
                decoded = w.to(tl.float32) - 128.
        else:
            # Read each byte once and expand adjacent columns in registers.
            kw = i // 2 + tl.arange(0, BK // 2)
            v = tl.load(W + cols[:, None] * (K // 2) + kw[None, :], cols[:, None] < N, other=0)
            code = tl.interleave(v & 15, v >> 4).to(tl.float32)
            if ASYM:
                zero = tl.load(Z + where, cols < N, other=0)
                decoded = code - zero[:, None].to(tl.float32)
            else:
                decoded = code - 8.
        b = (decoded * scale[:, None].to(tl.float32)).to(X.dtype.element_ty)
        acc = tl.dot(x, tl.trans(b), acc)
    tl.store(Y + (partial * M + rows[:, None]) * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _sum_parts(X, Y, SIZE, COUNT: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    values = tl.load(X + tl.arange(0, COUNT)[:, None] * SIZE + offsets[None, :],
                     offsets[None, :] < SIZE, other=0.)
    tl.store(Y + offsets, tl.sum(values, 0), offsets < SIZE)


def tiles(m, n, k, group):
    bm = 16 if m <= 16 else 64
    bk = 64 if group % 64 == 0 else 32
    grid = triton.cdiv(m, bm) * triton.cdiv(n, 64)
    # Limit the partial buffer to small row counts. A long prefill supplies
    # enough independent output tiles without an extra reduction.
    split = 1
    if m <= 128 and k >= 2048:
        if grid <= 80 and (m <= 16 or grid <= 40):
            split = 8
        elif grid <= 160 or (m <= 64 and grid <= 224 and k >= 4096):
            split = 4
    return bm, bk, grid, split


def linear(x, weight, scales, zeros, group, byte, out=None, *, fp8=False):
    k, n = x.shape[-1], weight.shape[0]
    m = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n)) if out is None else out
    bm, bk, grid, split = tiles(m, n, k, group)
    work = x.new_empty((split, *y.shape), dtype=torch.float32) if split > 1 else y
    _linear[(grid, split)](
        x.contiguous(), weight, scales, zeros if zeros is not None else weight, work,
        m, n, k, group, byte, fp8, zeros is not None, bm, 64, bk, split, num_warps=4, num_stages=3)
    if split > 1:
        _sum_parts[(triton.cdiv(m*n, 256),)](work, y, m*n, split)
    return y
