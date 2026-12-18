"""SAVE-only projection kernels. LOAD restores the graph directly from Foundry."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expand(GROUP, SINGLE, B, IDS, Y, ROWS:tl.constexpr, WIDTH:tl.constexpr,
            N:tl.constexpr, R:tl.constexpr, STRIDE:tl.constexpr, BLOCK:tl.constexpr,
            VECTOR_STRIDE:tl.constexpr):
    row = tl.program_id(0)
    key = tl.load(IDS+row).to(tl.int32)
    if key > 0:
        before = tl.load(IDS+row-1,row>0,0)
        after = tl.load(IDS+row+1,row+1<ROWS,0)
        single = (before != key) & (after != key)
        slot = key-1
        base = row*WIDTH + slot*R
        n = tl.program_id(1)*BLOCK + tl.arange(0,BLOCK)
        acc = tl.zeros((BLOCK,),tl.float32)
        # Match FP32 GEMV's independent products and GEMM's fused accumulation.
        for r in range(0,R):
            b = tl.load(B+(slot*N+n)*R+r,n<N,0.)
            v = (slot*R+r)*VECTOR_STRIDE+row if VECTOR_STRIDE else base+r
            x = tl.where(single,tl.load(SINGLE+v),tl.load(GROUP+base+r))
            acc = tl.where(single,acc+x*b,tl.fma(x,b,acc))
        y = Y+row*STRIDE+n
        value = tl.load(y,n<N,0.).to(tl.float32)
        tl.store(y,value+acc,n<N)


def update(ids, low, projections, x, out):
    rows = x.numel()//x.shape[-1]
    values = x.reshape(rows,-1).float()
    grouped, single = low.unbind()
    for region,a,b in projections:
        # All factors are stable views. A row can change identity at replay
        # without changing either cuBLAS descriptor or reading a host selector.
        matrix = a.flatten(0,1)
        # The dot product is symmetric. Iterate over the shorter of the two
        # row axes, with contiguous GEMV outputs in either orientation.
        width = matrix.shape[0]
        if rows > 1:
            torch.mm(values,matrix.t(),out=grouped[:rows])
        stride = 0
        if 1 < width < rows:
            vectors = single.view(width,-1)
            stride = vectors.stride(0)
            for col in range(width):
                torch.mv(values,matrix[col],out=vectors[col,:rows])
        else:
            for row in range(rows):
                torch.mv(matrix,values[row],out=single[row])
        y = out[...,region]
        _expand[(rows,triton.cdiv(y.shape[-1],256))](grouped if rows>1 else single,single,b,ids,y,rows,
            width,y.shape[-1],a.shape[1],out.shape[-1],256,stride,enable_fp_fusion=False)
    return out


@triton.jit
def _routed_up(LOW, B, IDS, Y, WIDTH:tl.constexpr, N:tl.constexpr, R:tl.constexpr,
               STRIDE:tl.constexpr, SINGLE:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    key = tl.load(IDS+row).to(tl.int32)
    if key > 0:
        slot = key-1
        n = tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
        acc = tl.zeros((BLOCK,),tl.float32)
        part = tl.zeros((BLOCK,),tl.float32)
        for r in tl.static_range(R):
            x = tl.load(LOW+row*WIDTH+slot*R+r)
            b = tl.load(B+(slot*N+n)*R+r,n<N,0.)
            # The rank-16 single-vector reference reduces two eight-wide sums.
            if SINGLE and R==16 and r>=8:
                part = tl.fma(x,b,part)
            else:
                acc = tl.fma(x,b,acc)
        y = Y+row*STRIDE+n
        value = tl.load(y,n<N,0.).to(tl.float32)
        tl.store(y,value+(acc+part),n<N)


def routed_update(ids, low, projections, x, out):
    """Project the whole bank once, then expand just the selected slot of each row."""
    values = x.reshape(-1,x.shape[-1]).float()
    rows = values.shape[0]
    for region,a,b in projections:
        matrix = a.flatten(0,1)
        if rows==1:
            torch.mv(matrix,values[0],out=low[0])
        else:
            torch.mm(values,matrix.t(),out=low[:rows])
        y = out[...,region]
        _routed_up[(rows,triton.cdiv(y.shape[-1],128))](low,b,ids,y,matrix.shape[0],y.shape[-1],
            a.shape[1],out.shape[-1],rows==1,128)
    return out
