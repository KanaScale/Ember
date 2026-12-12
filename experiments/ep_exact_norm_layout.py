from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl

@g.jit
def add_norm(VALUE,RESIDUAL,WEIGHT,EPS:gl.constexpr):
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
