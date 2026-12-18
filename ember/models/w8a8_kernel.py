"""Native group-scaled W8A8. Imported only on an enabled CUDA projection."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .weight_only_kernel import tiles, _sum_parts


@triton.jit
def _quantize(X, Q, S, G:tl.constexpr, FP8:tl.constexpr):
    i = tl.program_id(0)
    where = i*G+tl.arange(0,G)
    x = tl.load(X+where).to(tl.float32)
    limit = 448. if FP8 else 127.
    scale = tl.maximum(tl.max(tl.abs(x),0)/limit,1e-12)
    q = tl.maximum(-limit,tl.minimum(x/scale,limit))
    if not FP8:
        q = libdevice.rint(q)
    tl.store(Q+where,q)
    tl.store(S+i,scale)


@triton.jit
def _w8a8(X,W,SX,SW,Y,M,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,
          FP8:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SPLIT:tl.constexpr):
    pid,part = tl.program_id(0),tl.program_id(1)
    m = pid//tl.cdiv(N,BN)*BM+tl.arange(0,BM)
    n = pid%tl.cdiv(N,BN)*BN+tl.arange(0,BN)
    acc = tl.zeros((BM,BN),tl.float32)
    for group in range(part,K//G,SPLIT):
        k = group*G+tl.arange(0,G)
        a = tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0)
        b = tl.load(W+n[:,None]*K+k[None,:],n[:,None]<N,0)
        if FP8:
            a = a.to(tl.float8e4nv,bitcast=True)
            w = b.to(tl.float8e4nv,bitcast=True)
            product = tl.dot(a,tl.trans(w),out_dtype=tl.float32)
        else:
            w = (b ^ 128).to(tl.int8)
            product = tl.dot(a,tl.trans(w),out_dtype=tl.int32).to(tl.float32)
        sx = tl.load(SX+m*(K//G)+group,m<M,0.)
        sw = tl.load(SW+n*(K//G)+group,n<N,0.).to(tl.float32)
        acc += product*(sx[:,None]*sw[None,:])
    tl.store(Y+(part*M+m[:,None])*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


def linear(x,weight,scales,group,fp8,out=None):
    k,n = x.shape[-1],weight.shape[0]
    m = x.numel()//k
    y = x.new_empty((*x.shape[:-1],n)) if out is None else out
    bm,_,grid,split = tiles(m,n,k,group)
    q = x.new_empty((m,k),dtype=torch.float8_e4m3fn if fp8 else torch.int8)
    s = x.new_empty((m,k//group),dtype=torch.float32)
    _quantize[(s.numel(),)](x.contiguous(),q,s,group,fp8,num_warps=1)
    work = y if split==1 else x.new_empty((split,m,n),dtype=torch.float32)
    _w8a8[(grid,split)](q.view(torch.uint8) if fp8 else q,weight,s,scales,work,m,n,k,group,fp8,bm,64,split,num_warps=4,num_stages=3)
    if split>1:
        _sum_parts[(triton.cdiv(m*n,256),)](work,y,m*n,split)
    return y
