"""One launch: retain the residual in FP32 and return normalized BF16 activations."""
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm(VALUE, RESIDUAL, WEIGHT, WIDTH: tl.constexpr,
                 EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    mask = column < WIDTH
    offset = row * WIDTH + column
    value = tl.load(VALUE + offset, mask, 0).to(tl.float32)
    residual = tl.load(RESIDUAL + offset, mask, 0).to(tl.float32) + value
    variance = tl.sum(residual * residual, 0) / WIDTH
    weight = tl.load(WEIGHT + column, mask, 0).to(tl.float32)
    normalized = residual * tl.rsqrt(variance + EPS) * weight
    tl.store(RESIDUAL + offset, residual, mask)
    tl.store(VALUE + offset, normalized, mask)


def add_rmsnorm_fp32_residual(value, residual, weight, eps):
    width = value.shape[-1]
    _add_rmsnorm[(value.numel() // width,)](
        value, residual, weight, width, eps, triton.next_power_of_2(width),
        num_warps=4, enable_fp_fusion=False)
