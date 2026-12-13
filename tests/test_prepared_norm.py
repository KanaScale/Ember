from pathlib import Path
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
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
    def test_prefill_objects_checked_before_loading_and_bound_only_to_hidden_width(self):
        from ember.models.exact_cute_norm import prefill_norm_artifacts
        kernels = ModuleType('flashinfer.norm.kernels')
        kernels.rmsnorm = Mock()
        kernels.rmsnorm.get_sm_version.return_value = 90
        kernels.rmsnorm._torch_dtype_to_str.return_value = 'bfloat16'
        kernels.fused_add_rmsnorm = Mock()
        modules = {name: ModuleType(name) for name in ('cutlass','cutlass.runtime','tvm_ffi')}
        modules['cutlass'].__version__ = modules['tvm_ffi'].__version__ = '1'
        load = modules['cutlass.runtime'].load_module = Mock()
        modules[kernels.__name__] = kernels
        norm = SimpleNamespace(contract={'enable_pdl': True}, run=Mock())
        layer = SimpleNamespace(input_layernorm=SimpleNamespace(prepared=norm))
        model = SimpleNamespace(prepared_norm=norm, config=SimpleNamespace(hidden_size=5120),
                                model=SimpleNamespace(layers=[layer]))
        for kernel in (kernels.rmsnorm._get_compiled_rmsnorm_kernel,
                       kernels.fused_add_rmsnorm._get_compiled_fused_add_rmsnorm_kernel):
            kernel.return_value.export_to_c.side_effect = lambda p, name: Path(p).write_text(name)
        with fake_modules(modules), TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefill_norm_artifacts(model, root, saving=True)
            norm.contract['enable_pdl'] = False
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                prefill_norm_artifacts(model, root, saving=False)
            norm.contract['enable_pdl'] = True
            (root/'prefill-add.o').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                prefill_norm_artifacts(model, root, saving=False)
            load.assert_not_called()
            (root/'prefill-add.o').write_text('ember_add')
            prefill_norm_artifacts(model, root, saving=False)
            x = torch.empty(13,5120)
            layer.input_layernorm.prepared.run('out',x,'weight',1e-6)
            norm.add(x,'residual','weight',1e-6)
            load.return_value.ember_rms.assert_called_once_with(x,'weight','out',13,1e-6)
            load.return_value.ember_add.assert_called_once_with(x,'residual','weight',13,1e-6)
            norm.run.assert_not_called()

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
