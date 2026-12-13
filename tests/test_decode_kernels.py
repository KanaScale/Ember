"""Numerics across slot permutations, page boundaries and bucket padding."""
import unittest
import torch
from ember.distributed.config import ParallelConfig


class DecodeConfigTests(unittest.TestCase):
    def test_archive_identity(self):
        self.assertNotIn('decode_fusion', ParallelConfig('model', decode_fastpath=True).compatibility())
        self.assertTrue(ParallelConfig('model', decode_fastpath=True, decode_fusion=True).compatibility()['decode_fusion'])
        for values in ({'max_context':512}, {'dtype':'float32','attention':'torch'}, {'decode_fastpath':False}):
            with self.assertRaises(ValueError):
                ParallelConfig('model', **({'decode_fastpath':True,'decode_fusion':True} | values))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA numerical test')
class DecodeKernelTests(unittest.TestCase):
    def test_fp64_oracle_and_untouched_slots(self):
        from ember.models.decode_kernels import _prepare, _attend
        import triton
        torch.manual_seed(310)
        for length in (1,15,16,17,63,64,255,256):
            batch,heads,kvheads,dim=3,16,2,128
            context=64 if length<=64 else 256
            qkv=torch.randn(batch,(heads+2*kvheads)*dim,device='cuda',dtype=torch.bfloat16)
            qw,kw=(torch.randn(dim,device='cuda',dtype=torch.bfloat16) for _ in range(2))
            freq=1/(1000000**(torch.arange(0,dim,2,device='cuda').float()/dim))
            pos=torch.full((batch,),length-1,device='cuda',dtype=torch.long)
            slots=torch.randperm(batch*context,device='cuda').reshape(batch,context)
            write=slots[:,length-1].contiguous();lengths=torch.full((batch,),length,device='cuda',dtype=torch.long)
            key,value=(torch.randn(batch*context,kvheads,dim,device='cuda',dtype=torch.bfloat16) for _ in range(2))
            initial_key,initial_value=key.clone(),value.clone()
            q=torch.empty(batch,heads,dim,device='cuda',dtype=torch.bfloat16)
            _prepare[(batch,heads+kvheads)](qkv,qw,kw,freq,pos,write,q,key,value,
                heads,kvheads,dim,1e-6,qkv.stride(0),num_warps=4,enable_fp_fusion=False)
            q0,k0,v0=qkv.split((heads*dim,kvheads*dim,kvheads*dim),-1)
            def reference(x,w,h):
                x=x.reshape(batch,h,dim).double()
                z=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*w.double()).bfloat16().double()
                phase=pos.double()[:,None]*freq.double()[None,:]
                phase=torch.cat((phase,phase),-1)[:,None,:]
                partner=torch.cat((-z[...,dim//2:],z[...,:dim//2]),-1)
                return (z*phase.cos()+partner*phase.sin()).bfloat16()
            def close_to_fp64(actual,expected):
                nrmse=(actual.double()-expected.double()).square().mean().sqrt()/expected.double().square().mean().sqrt()
                self.assertLess(float(nrmse),.001)
            close_to_fp64(q,reference(q0,qw,heads))
            close_to_fp64(key[write],reference(k0,kw,kvheads))
            torch.testing.assert_close(value[write],v0.reshape(batch,kvheads,dim),rtol=0,atol=0)
            keep=torch.ones(batch*context,device='cuda',dtype=torch.bool);keep[write]=False
            torch.testing.assert_close(key[keep],initial_key[keep],rtol=0,atol=0)
            torch.testing.assert_close(value[keep],initial_value[keep],rtol=0,atol=0)
            output=torch.empty_like(q)
            _attend[(batch,heads)](q,key,value,slots,lengths,output,heads,kvheads,dim,context,
                                   triton.next_power_of_2(context),num_warps=4)
            ks=key[slots[:,:length]].repeat_interleave(heads//kvheads,2).double()
            vs=value[slots[:,:length]].repeat_interleave(heads//kvheads,2).double()
            score=torch.einsum('bhd,bchd->bhc',q.double(),ks)/dim**.5
            expected=torch.einsum('bhc,bchd->bhd',score.softmax(-1),vs).bfloat16()
            close_to_fp64(output,expected)

    def test_slot_and_length_boundaries(self):
        from ember.models.decode_kernels import short_decode
        from flashinfer.norm import rmsnorm
        from flashinfer.rope import apply_rope_pos_ids
        torch.manual_seed(91)
        device, dtype = 'cuda', torch.bfloat16
        heads, kvheads, dim = 16, 2, 128
        for context, batch in ((64,1),(64,3),(64,64),(256,8)):
            qkv = torch.randn(batch,(heads+2*kvheads)*dim,device=device,dtype=dtype)
            qw, kw = (torch.randn(dim,device=device,dtype=dtype) for _ in range(2))
            freq = 1 / (1000000 ** (torch.arange(0,dim,2,device=device).float()/dim))
            positions = torch.arange(batch,device=device,dtype=torch.long) * 3 + 25
            contexts = torch.randperm(batch*context,device=device).reshape(batch,context)
            lengths = torch.tensor([min(context, n) for n in ([1,15,16,17,63,64,255,256]*8)[:batch]],device=device)
            slots = contexts.gather(1,(lengths-1)[:,None]).flatten()
            key, value = (torch.randn(batch*context,kvheads,dim,device=device,dtype=dtype) for _ in range(2))
            expected_k, expected_v = key.clone(), value.clone()
            q,k,v = qkv.split((heads*dim,kvheads*dim,kvheads*dim),-1)
            q = rmsnorm(q.reshape(-1,dim),qw,1e-6).reshape(batch,heads,dim)
            k = rmsnorm(k.reshape(-1,dim),kw,1e-6).reshape(batch,kvheads,dim)
            q,k = apply_rope_pos_ids(q,k,positions,interleave=False,rope_theta=1000000)
            expected_k[slots], expected_v[slots] = k, v.reshape(batch,kvheads,dim)
            actual = short_decode(qkv,qw,kw,freq,positions,slots,contexts,lengths,
                                  key,value,heads,kvheads,dim,1e-6)
            torch.testing.assert_close(key,expected_k,atol=.03125,rtol=.02)
            torch.testing.assert_close(value,expected_v,atol=0,rtol=0)
            ks = expected_k[contexts].repeat_interleave(heads//kvheads,2).float()
            vs = expected_v[contexts].repeat_interleave(heads//kvheads,2).float()
            logits = torch.einsum('bhd,bchd->bhc',q.float(),ks) / dim**.5
            mask = torch.arange(context,device=device)[None,:]>=lengths[:,None]
            logits.masked_fill_(mask[:,None,:],-float('inf'))
            reference = torch.einsum('bhc,bchd->bhd',logits.softmax(-1),vs).flatten(1)
            torch.testing.assert_close(actual.float(),reference,atol=.04,rtol=.04)


if __name__=='__main__':
    unittest.main()
