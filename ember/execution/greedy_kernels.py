"""Fused GPU reductions for the vocabulary-parallel greedy output contract."""
import torch
import triton
import triton.language as tl


@triton.jit
def _local_candidate(LOGITS, OUT, STRIDE: tl.constexpr, VALID: tl.constexpr,
                     START: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(LOGITS + row * STRIDE + col, col < VALID, float('-inf')).to(tl.float32)
    nan = (value != value) & (col < VALID)
    any_nan = tl.max(nan.to(tl.int32), 0) != 0
    score = tl.max(tl.where(nan, float('-inf'), value), 0)
    eligible = (col < VALID) & tl.where(any_nan, nan, value == score)
    index = tl.min(tl.where(eligible, col, 2147483647), 0)
    token = tl.where(VALID > 0, index + START, VOCAB)
    score = tl.where(any_nan, float('nan'), score)
    tl.store(OUT + row * 4, score)
    tl.store(OUT + row * 4 + 1, token.to(tl.float32))
    tl.store(OUT + row * 4 + 2, 0.0)
    tl.store(OUT + row * 4 + 3, 0.0)


@triton.jit
def _select_candidates(CANDIDATES, OUT, ROWS: tl.constexpr, WORLD: tl.constexpr,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    # Image execution uses one binary across all request batch sizes.
    stride = tl.num_programs(0) if ROWS is None else ROWS
    offset = (rank * stride + row) * 4
    score = tl.load(CANDIDATES + offset, rank < WORLD, float('-inf'))
    token = tl.load(CANDIDATES + offset + 1, rank < WORLD, 2147483647).to(tl.int32)
    nan = (score != score) & (rank < WORLD)
    any_nan = tl.max(nan.to(tl.int32), 0) != 0
    maximum = tl.max(tl.where(nan, float('-inf'), score), 0)
    eligible = (rank < WORLD) & tl.where(any_nan, nan, score == maximum)
    winner = tl.min(tl.where(eligible, token, 2147483647), 0)
    tl.store(OUT + row, winner.to(tl.int64))


def local_candidate(logits, start, vocab_size):
    rows = logits.reshape(-1, logits.shape[-1])
    valid = min(rows.shape[-1], max(0, vocab_size-start))
    result = torch.empty((rows.shape[0], 4), dtype=torch.float32, device=rows.device)
    _local_candidate[(rows.shape[0],)](rows, result, rows.stride(0), valid, start,
        vocab_size, triton.next_power_of_2(max(1, valid)), num_warps=16 if valid > 16384 else 4)
    return result


def select_candidates(candidates):
    world, rows, _ = candidates.shape
    result = torch.empty(rows, dtype=torch.int64, device=candidates.device)
    _select_candidates[(rows,)](candidates, result, rows, world,
                                triton.next_power_of_2(world), num_warps=4)
    return result
