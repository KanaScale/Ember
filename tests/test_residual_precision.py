"""Residual updates must survive BF16 rounding and native graph replay."""
import unittest
import torch
from ember.models.dense import RMSNorm
from ember.models.llama import LlamaConfig
from ember.models.qwen3 import Qwen3Config
from ember.models.tp_fastpath import add_norm


class ResidualPrecisionTests(unittest.TestCase):
    def test_small_updates_survive(self):
        self.assertTrue(LlamaConfig.residual_in_fp32)
        self.assertFalse(Qwen3Config.residual_in_fp32)
        residual = torch.full((2,64),128.0)
        norm = RMSNorm(64,1e-5).bfloat16()
        for _ in range(44):
            _,residual = add_norm(torch.full((2,64),0.125,dtype=torch.bfloat16),residual,norm,False)
        torch.testing.assert_close(residual,torch.full_like(residual,133.5),atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA kernel oracle')
    def test_fp64_oracle_and_graph_replay(self):
        from ember.models.residual_norm import add_rmsnorm_fp32_residual
        torch.manual_seed(1729)
        for batch,width in ((1,2048),(3,1536),(16,2048),(128,2048)):
            value=torch.randn(batch,width,device='cuda',dtype=torch.bfloat16)
            residual=torch.randn(batch,width,device='cuda',dtype=torch.float32)*8
            weight=torch.randn(width,device='cuda',dtype=torch.bfloat16)
            v0,r0=value.clone(),residual.clone()
            sum32=r0+v0.float()
            reference=(sum32.double()*torch.rsqrt(sum32.double().square().mean(-1,keepdim=True)+1e-5)*weight.double())
            add_rmsnorm_fp32_residual(value,residual,weight,1e-5)
            torch.testing.assert_close(residual,sum32,rtol=0,atol=0)
            error=(value.double()-reference).square().mean().sqrt()/reference.square().mean().sqrt()
            self.assertLess(float(error),0.002)
            expected=value.clone()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                add_rmsnorm_fp32_residual(value,residual,weight,1e-5)
            pointers=(value.data_ptr(),residual.data_ptr())
            value.copy_(v0);residual.copy_(r0)
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(value,expected,rtol=0,atol=0)
            torch.testing.assert_close(residual,sum32,rtol=0,atol=0)
            self.assertEqual(pointers,(value.data_ptr(),residual.data_ptr()))


if __name__=='__main__':
    unittest.main()
