"""Fixed-shape top8 routing for the qualified EP decode graph."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _route(PROBS, SCORES, IDS, LOGITS: tl.constexpr = False):
    row = tl.program_id(0)
    expert = tl.arange(0, 128)
    slots = tl.arange(0, 8)
    values = tl.load(PROBS + row * 128 + expert).to(tl.float32)
    if LOGITS:
        values = libdevice.exp(values - tl.max(values, 0))
        lanes = tl.arange(0, 32)
        total = tl.full((32,), 0, tl.float32)
        for block in tl.static_range(4):
            total = total + tl.gather(values, lanes + block * 32, 0)
        for bit in tl.static_range(4, -1, -1):
            total = total + tl.gather(total, lanes ^ (1 << bit), 0)
        denominator = tl.sum(tl.where(lanes == 0, total, 0), 0)
        values = tl.div_rn(values, denominator)
    selected = tl.full((8,), 0, tl.float32)
    indices = tl.full((8,), 0, tl.int32)
    for k in tl.static_range(8):
        maximum = tl.max(values, 0)
        index = tl.min(tl.where(values == maximum, expert, 2147483647), 0)
        selected = tl.where(slots == k, maximum, selected)
        indices = tl.where(slots == k, index, indices)
        values = tl.where(expert == index, -float('inf'), values)
    # Match PyTorch gatherTopK order, then its 32-slot small-K bitonic sort.
    # This preserves the original ordering of equal FP32 probabilities.
    minimum = tl.min(selected, 0)
    order_key = indices + tl.where(selected == minimum, 128, 0)
    rank = tl.sum((order_key[:, None] > order_key[None, :]).to(tl.int32), 1)
    inverse = tl.sum(tl.where(rank[:, None] == slots[None, :], slots[:, None], 0), 0)
    selected = tl.gather(selected, inverse, 0)
    indices = tl.gather(indices, inverse, 0)
    lanes = tl.arange(0, 32)
    values32 = tl.gather(selected, lanes % 8, 0)
    ids32 = tl.gather(indices, lanes % 8, 0)
    valid = lanes < 8
    for size in tl.static_range(1, 6):
        for step in tl.static_range(size - 1, -1, -1):
            stride = 1 << step
            partner = lanes ^ stride
            other = tl.gather(values32, partner, 0)
            other_id = tl.gather(ids32, partner, 0)
            other_valid = tl.gather(valid, partner, 0)
            low = (lanes & stride) == 0
            a = tl.where(low, values32, other)
            b = tl.where(low, other, values32)
            va = tl.where(low, valid, other_valid)
            vb = tl.where(low, other_valid, valid)
            direction = (lanes & (1 << size)) != 0 if size < 5 else tl.full((32,), False, tl.int1)
            swap = (((a > b) & va) | ~vb) == direction
            values32 = tl.where(swap, other, values32)
            ids32 = tl.where(swap, other_id, ids32)
            valid = tl.where(swap, other_valid, valid)
    selected = tl.gather(values32, slots, 0)
    indices = tl.gather(ids32, slots, 0)
    normalized = tl.div_rn(selected, tl.sum(selected, 0))
    tl.store(SCORES + row * 8 + slots, normalized)
    tl.store(IDS + row * 8 + slots, indices)

def route_top8(probs, *, from_logits=False):
    scores = torch.empty((probs.shape[0], 8), device=probs.device, dtype=torch.float32)
    ids = torch.empty((probs.shape[0], 8), device=probs.device, dtype=torch.int32)
    _route[(probs.shape[0],)](probs, scores, ids, LOGITS=from_logits, num_warps=1,
                               enable_fp_fusion=not from_logits)
    return scores, ids
