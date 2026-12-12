"""Four-token EP experts: packed weights, FP32 SwiGLU, fixed-slot combine.

Selected at model preparation for the qualified 2048/768/32-local-expert shape.
Empty experts skip both GEMMs; active rows keep the original BF16 boundaries.
"""
import torch,triton,triton.language as tl
@triton.jit
def _up(X,IDS,W,A,START:tl.constexpr):
 e,n=tl.program_id(0),tl.program_id(1)*32+tl.arange(0,32)
 rows=tl.arange(0,4);slots=tl.arange(0,8)
 ids=tl.load(IDS+rows[:,None]*8+slots[None,:])
 active=tl.sum((ids==e+START).to(tl.int32),1)>0
 if tl.sum(active.to(tl.int32),0)>0:
  m=tl.arange(0,16);k=tl.arange(0,64)
  valid=(m<4)&tl.gather(active,m%4,0)
  gate=tl.full((16,32),0,tl.float32);up=tl.full((16,32),0,tl.float32)
  for block in range(32):
   kk=block*64+k
   x=tl.load(X+m[:,None]*2048+kk[None,:],valid[:,None],0)
   base=e*1536*2048+((n//32)*64+n%32)*2048
   u=tl.load(W+base[None,:]+kk[:,None])
   g=tl.load(W+(base+32*2048)[None,:]+kk[:,None])
   up=tl.dot(x,u,up);gate=tl.dot(x,g,gate)
  inv=tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;",constraints="=f,f",args=[1.+tl.exp(-gate)],dtype=tl.float32,is_pure=True,pack=1)
  act=(gate*inv)*up
  tl.store(A+e*4*768+m[:,None]*768+n[None,:],act,valid[:,None])
@triton.jit
def _down(A,IDS,W,Y,START:tl.constexpr):
 e,n=tl.program_id(0),tl.program_id(1)*64+tl.arange(0,64)
 rows=tl.arange(0,4);slots=tl.arange(0,8)
 ids=tl.load(IDS+rows[:,None]*8+slots[None,:])
 active=tl.sum((ids==e+START).to(tl.int32),1)>0
 if tl.sum(active.to(tl.int32),0)>0:
  m=tl.arange(0,16);k=tl.arange(0,64)
  valid=(m<4)&tl.gather(active,m%4,0)
  acc=tl.full((16,64),0,tl.float32)
  for block in range(12):
   kk=block*64+k
   a=tl.load(A+e*4*768+m[:,None]*768+kk[None,:],valid[:,None],0)
   w=tl.load(W+e*2048*768+n[None,:]*768+kk[:,None])
   acc=tl.dot(a,w,acc)
  tl.store(Y+e*4*2048+m[:,None]*2048+n[None,:],acc,valid[:,None])
@triton.jit
def _finish(Y,IDS,SCORES,O,START:tl.constexpr):
 row=tl.program_id(0);col=tl.program_id(1)*256+tl.arange(0,256)
 total=tl.full((256,),0,tl.float32)
 for slot in tl.static_range(8):
  e=tl.load(IDS+row*8+slot)-START
  score=tl.load(SCORES+row*8+slot)
  v=tl.load(Y+e*4*2048+row*2048+col,(e>=0)&(e<32),0).to(tl.float32)
  total=tl.fma(v,score,total)
 tl.store(O+row*2048+col,total)
def small_experts(x,ids,scores,w1,w2,start):
 a=torch.empty((32,4,768),device=x.device,dtype=x.dtype)
 y=torch.empty((32,4,2048),device=x.device,dtype=x.dtype)
 out=torch.empty_like(x)
 _up[(32,24)](x,ids,w1,a,start,num_warps=4,num_stages=3,enable_fp_fusion=False)
 _down[(32,32)](a,ids,w2,y,start,num_warps=4,num_stages=3,enable_fp_fusion=False)
 _finish[(4,8)](y,ids,scores,out,start,num_warps=4)
 return out
