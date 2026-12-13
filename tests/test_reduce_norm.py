"""CPU invariants for deferred reductions and fresh-process workspace binding."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from ember.models.tp_fastpath import ResidualBackbone, add_norm
from ember.distributed.reduce_norm import ReduceNorm
from ember.distributed.collective import Collective
from ember.distributed.config import ParallelConfig
from ember.models.adapter import validate_model_execution


class ReduceNormTests(unittest.TestCase):
    def collective(self):
        c = Collective(None, 16, dtype=torch.float32, topology=(0, 4))
        c.buffer = torch.zeros(16)
        c._reduce = lambda value: value.mul_(4)
        return c

    def test_scope_defers_only_row_reduction_and_restores_after_exception(self):
        c = self.collective(); x = torch.ones(2,4); w = torch.eye(4)
        expected = c.linear_reduce(x,w)
        with self.assertRaisesRegex(RuntimeError,'forward'):
            with c.reduce_norm_scope():
                torch.testing.assert_close(c.all_reduce(x),expected)
                row = c.linear_reduce(x,w)
                torch.testing.assert_close(row,x)
                self.assertEqual(row.data_ptr(),c.buffer.data_ptr())
                raise RuntimeError('forward')
        torch.testing.assert_close(c.linear_reduce(x,w),expected)

    def test_all_layer_boundaries_and_final_norm_reduce_once(self):
        c = self.collective(); w = torch.eye(4) / 8
        class Norm:
            def __call__(self,x): return x / (x.square().mean(-1,keepdim=True)+1).sqrt()
        norm = Norm()
        layers=[SimpleNamespace(input_layernorm=norm,post_attention_layernorm=norm,
            self_attn=SimpleNamespace(forward=lambda x,*a:c.linear_reduce(x,w)),
            mlp=lambda x:c.linear_reduce(x,w)) for _ in range(3)]
        model=SimpleNamespace(embed_tokens=lambda ids:c.all_reduce(ids),layers=layers,
                              residual_in_fp32=False,fused=False,norm=norm)
        ids=torch.arange(8).reshape(2,4).float()/8
        expected=ResidualBackbone._run(model,ids,'forward',())
        calls=[]
        def fused(value,residual,norm,enabled):
            calls.append(1)
            return add_norm(value*4,residual,norm,False)
        with c.reduce_norm_scope():
            actual=ResidualBackbone._run(model,ids,'forward',(),reduce_norm=SimpleNamespace(add=fused))
        torch.testing.assert_close(actual,expected)
        self.assertEqual(len(calls),6)

    def test_workspace_registers_current_peer_addresses_and_external_flags(self):
        owner=object.__new__(ReduceNorm);owner.contract={'version':1}
        owner.workspace=SimpleNamespace(buffer_flags=torch.zeros(9,dtype=torch.int32),
                                        mc_ptr=101,uc_ptrs_dev=202,uc_ptr_local=303)
        resources=Mock();owner.register_resources(resources)
        self.assertEqual(resources.tensor.call_args.kwargs['content'],'external')
        self.assertIs(resources.handle.call_args.args[1],owner.workspace)
        self.assertEqual(set(resources.handle.call_args.kwargs['pointers'].values()),{101,202,303})

    def test_new_archive_contract_and_unsupported_modes(self):
        old=ParallelConfig('model',world_size=4,decode_fastpath=True)
        new=ParallelConfig('model',world_size=4,decode_fastpath=True,decode_reduce_norm=True)
        self.assertNotIn('decode_reduce_norm',old.compatibility())
        self.assertTrue(new.compatibility()['decode_reduce_norm'])
        for kwargs in ({'world_size':2,'decode_fastpath':True},{'world_size':4},
                       {'world_size':4,'decode_fastpath':True,'decode_fusion':True}):
            with self.assertRaises(ValueError):ParallelConfig('model',decode_reduce_norm=True,**kwargs)
        with self.assertRaisesRegex(ValueError,'BF16 residuals'):
            validate_model_execution(new,{'model_type':'llama'})


if __name__ == '__main__':unittest.main()
