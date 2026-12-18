"""One launch per MLA layer, with shared step angles prepared outside the layer loop."""
import triton
import triton.language as tl


@triton.jit
def _prepare(Q,K,C,CO,SI,SLOT,OUT,ROPE,LATENT,H:tl.constexpr,R:tl.constexpr,
             W:tl.constexpr,D:tl.constexpr,QROW:tl.constexpr,QHEAD:tl.constexpr,
             KROW:tl.constexpr,CROW:tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0,W)
    u = d % R
    other = (u+R//2)%R
    if head<H:
        src = Q+row*QROW+head*QHEAD
        dst = OUT+(row*H+head)*W
    else:
        src = K+row*KROW
        slot = tl.load(SLOT+row)
        dst = ROPE+slot*W
        i = tl.arange(0,D)
        tl.store(LATENT+slot*D+i,tl.load(C+row*CROW+i))
    x = tl.load(src+u).to(tl.float32)
    y = tl.load(src+other).to(tl.float32)
    cos = tl.load(CO+row*R+u)
    sin = tl.load(SI+row*R+u)
    z = x*cos+tl.where(u<R//2,-y,y)*sin
    tl.store(dst+d,tl.where(d<R,z,0.))


def prepare(q,k,c,angles,slots,cache,layer):
    n,h,r = q.shape
    width = cache.rope.shape[-1]
    result = q.new_empty((n,h,width))
    _prepare[(n,h+1)](q,k,c,*angles,slots,result,cache.rope[layer],cache.latent[layer],
        h,r,width,c.shape[-1],q.stride(0),q.stride(1),k.stride(0),c.stride(0),
        num_warps=1,enable_fp_fusion=False)
    return result
