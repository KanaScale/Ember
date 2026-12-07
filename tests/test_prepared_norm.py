from pathlib import Path
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock,patch
import torch
from ember.models.prepared_norm import PreparedNorm


@contextmanager
def fake_modules(modules):
    previous={name:sys.modules.get(name) for name in modules}
    for name,module in modules.items():
        module.__spec__=ModuleSpec(name,loader=None)
        sys.modules[name]=module
    try:
        yield
    finally:
        for name,module in previous.items():
            if module is None:sys.modules.pop(name,None)
            else:sys.modules[name]=module


class PreparedNormTests(unittest.TestCase):
    def test_selection_is_frozen_and_both_backends_keep_output_and_residual(self):
        for use_cuda in (False,True):
            package=ModuleType('flashinfer');norm=ModuleType('flashinfer.norm');utils=ModuleType('flashinfer.utils')
            norm.__file__=str(Path(__file__))
            package.norm=norm;package.utils=utils
            norm._use_cuda_norm=Mock(return_value=use_cuda)
            utils.device_support_pdl=Mock(return_value=True)
            def normalize(out,x,w,eps):
                out.copy_(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)*w)
            def add(x,r,w,eps):
                r.add_(x);normalize(x,r,w,eps)
            cuda=Mock()
            cuda.rmsnorm.side_effect=lambda out,x,w,eps,pdl:normalize(out,x,w,eps)
            cuda.fused_add_rmsnorm.side_effect=lambda x,r,w,eps,pdl:add(x,r,w,eps)
            norm.get_norm_module=Mock(return_value=cuda)
            norm.rmsnorm_cute=lambda x,w,out,eps,**kw:normalize(out,x,w,eps)
            norm.fused_add_rmsnorm_cute=lambda x,r,w,eps,**kw:add(x,r,w,eps)
            with fake_modules({'flashinfer':package,'flashinfer.norm':norm,'flashinfer.utils':utils}),patch('torch.cuda.get_device_capability',return_value=(9,0)):
                prepared=PreparedNorm('cuda:0')
                norm._use_cuda_norm.side_effect=AssertionError('selection reached hot path')
                utils.device_support_pdl.side_effect=AssertionError('PDL query reached hot path')
                x=torch.arange(1,9,dtype=torch.float32).reshape(2,4);w=torch.ones(4)
                expected=torch.nn.functional.rms_norm(x,(4,),w,1e-6)
                torch.testing.assert_close(prepared.rmsnorm(x,w,1e-6),expected)
                original=x.clone();r=torch.ones_like(x)
                prepared.add(x,r,w,1e-6)
                torch.testing.assert_close(r,original+1)
                torch.testing.assert_close(x,torch.nn.functional.rms_norm(original+1,(4,),w,1e-6))
                self.assertEqual(prepared.contract['backend'],'cuda-jit' if use_cuda else 'cute-dsl')
                self.assertTrue(prepared.contract['enable_pdl'])


if __name__=='__main__':unittest.main()
