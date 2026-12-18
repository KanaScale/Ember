"""Fixed routing slots for per-row INT8 weights, BF16 activations and FP32 sums."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, IDS, W, S, Y, MAP, FIRST:tl.constexpr, COUNT:tl.constexpr, REUSE:tl.constexpr,
             K:tl.constexpr, N:tl.constexpr, BLOCK:tl.constexpr, ROWS:tl.constexpr):
    slot = tl.program_id(0)
    row = tl.program_id(1)*ROWS+tl.arange(0,ROWS)
    expert = tl.load(IDS+slot).to(tl.int32)
    if MAP is not None:
        expert = tl.load(MAP+expert)
    expert -= FIRST
    if (expert>=0) & (expert<COUNT):
        col = tl.arange(0,BLOCK)
        vec = tl.load(X+(slot//REUSE)*K+col,col<K,0).to(tl.float32)
        idx = expert*N+row
        weight = tl.load(W+idx[:,None]*K+col[None,:],(row[:,None]<N)&(col[None,:]<K),128)
        scale = tl.load(S+idx,row<N,0).to(tl.float32)
        out = tl.sum((weight.to(tl.float32)-128.)*vec[None,:],1)*scale
        tl.store(Y+slot*N+row,out,row<N)
    else:
        tl.store(Y+slot*N+row,0.,row<N)


def routed(x, ids, scores, bank, first, *, unreduced=False, destination=None):
    routes = ids.numel()
    def project(v, weight, scale, reuse):
        count,n,k = weight.shape
        out = torch.empty(routes,n,device=x.device,dtype=torch.float32)
        _project[(routes,triton.cdiv(n,8))](v,ids,weight,scale,out,
                                          getattr(bank,'placement',None),first,count,reuse,
                                          k,n,triton.next_power_of_2(k),8)
        return out
    gu = project(x.contiguous(),bank.gate_up_proj,bank.gate_up_proj_scale,ids.shape[1])
    g,u = gu.chunk(2,dim=-1)
    a = (torch.nn.functional.silu(g)*u).to(x.dtype)
    y = project(a,bank.down_proj,bank.down_proj_scale,1)
    weighted = torch.mul(y.view(*ids.shape,-1),scores.unsqueeze(-1),out=destination)
    return weighted if unreduced or hasattr(bank,'placement') else weighted.sum(1).to(x.dtype)
