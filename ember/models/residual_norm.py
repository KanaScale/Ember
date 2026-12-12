"""One launch: retain the residual in FP32 and return normalized BF16 activations."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def cute_row_sum(x, WIDTH: tl.constexpr):
    # Match CuTe RMSNorm's BF16 vector-8 layout and ascending warp butterfly.
    THREADS: tl.constexpr = 16 if WIDTH == 128 else 32
    lanes = tl.arange(0, THREADS)
    tiled = tl.reshape(x, (WIDTH // (THREADS * 8), THREADS, 8))
    values = tl.reshape(tl.trans(tiled, (1, 0, 2)), (THREADS, WIDTH // THREADS))
    local = tl.full((THREADS,), 0, tl.float32)
    for column in tl.static_range(WIDTH // THREADS):
        local = local + tl.reshape(tl.gather(values,
            tl.full((THREADS, 1), column, tl.int32), 1), (THREADS,))
    for bit in tl.static_range(4 if THREADS == 16 else 5):
        local = local + tl.gather(local, lanes ^ (1 << bit), 0)
    return tl.sum(tl.where(lanes == 0, local, 0), 0)


@triton.jit
def _add_rmsnorm(VALUE, RESIDUAL, WEIGHT, WIDTH: tl.constexpr,
                 EPS: tl.constexpr, BLOCK: tl.constexpr, ROUND_STORAGE: tl.constexpr = False):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    mask = column < WIDTH
    offset = row * WIDTH + column
    value = tl.load(VALUE + offset, mask, 0).to(tl.float32)
    residual = tl.load(RESIDUAL + offset, mask, 0).to(tl.float32) + value
    if ROUND_STORAGE:
        residual = residual.to(RESIDUAL.dtype.element_ty).to(tl.float32)
    if ROUND_STORAGE:
        variance = cute_row_sum(residual * residual, BLOCK) / WIDTH
    else:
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


def add_rmsnorm_bf16_residual(value, residual, weight, eps):
    width = value.shape[-1]
    if width == 2048:
        _add_rmsnorm_bf16_2048[(value.numel() // width,)](
            value, residual, weight, eps, num_warps=1, enable_fp_fusion=False)
        return
    _add_rmsnorm[(value.numel() // width,)](
        value, residual, weight, width, eps, triton.next_power_of_2(width),
        ROUND_STORAGE=True, num_warps=4, enable_fp_fusion=False)


@gluon.jit
def _add_rmsnorm_bf16_2048(VALUE,RESIDUAL,WEIGHT,EPS:gl.constexpr):
    layout:gl.constexpr=gl.BlockedLayout([1,8],[32,1],[1,1],[1,0])
    lanes=gl.arange(0,32,layout=gl.SliceLayout(1,layout))
    index=gl.arange(0,64,layout=gl.SliceLayout(0,layout))
    col=lanes[:,None]*8+(index[None,:]//8)*256+index[None,:]%8
    offset=gl.program_id(0)*2048+col
    r=(gl.load(RESIDUAL+offset).to(gl.float32)+gl.load(VALUE+offset).to(gl.float32)).to(RESIDUAL.dtype.element_ty).to(gl.float32)
    squares=r*r
    total=gl.full((32,),0,gl.float32,gl.SliceLayout(1,layout))
    for j in gl.static_range(64):
        part=gl.gather(squares,gl.full((32,1),j,gl.int32,layout),1)
        total=total+gl.sum(part,1)
    for bit in gl.static_range(5):
        total=total+gl.gather(total,lanes^(1<<bit),0)
    inv=gl.rsqrt(total/2048+EPS)
    w=gl.load(WEIGHT+col).to(gl.float32)
    gl.store(RESIDUAL+offset,r)
    gl.store(VALUE+offset,r*inv[:,None]*w)
