from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import torch

from ember.models.adapter import validate_model_execution
from ember.models.dense_tp import PackedAttention
from ember.distributed.config import ParallelConfig
from tests.test_activation_arena import model_for, cache_for


class PrefillPrepareTests(unittest.TestCase):
    @torch.inference_mode()
    def test_decode_consumes_fused_query_without_duplicate_kv_write(self):
        model=model_for();a=model.model.layers[1].self_attn
        storage=torch.zeros(32,2,3,a.num_kv_heads,a.head_dim)
        key=storage[:,0].permute(1,0,2,3);value=storage[:,1].permute(1,0,2,3)
        cache=SimpleNamespace(key=key,value=value,paged=Mock(return_value='paged'),write=Mock())
        q=torch.randn(3,a.num_heads,a.head_dim);fused=Mock(return_value=q)
        a.decode_qkv_prepare=fused
        attention=SimpleNamespace(run=Mock(return_value=q))
        positions=torch.tensor([128,2063,4095]);slots=torch.tensor([4,8,21])
        a(torch.randn(3,model.config.hidden_size),1,positions,slots,None,None,cache,attention)
        args=fused.call_args.args
        self.assertIs(args[3],positions);self.assertIs(args[4],slots)
        self.assertEqual(args[5].data_ptr(),key[1].data_ptr())
        self.assertEqual(args[5].stride(0),2*3*a.num_kv_heads*a.head_dim)
        self.assertEqual(args[6].data_ptr(),value[1].data_ptr())
        self.assertIs(attention.run.call_args.args[0],q)
        cache.write.assert_not_called()

    def test_gate_and_archive_identity(self):
        base=ParallelConfig('model',world_size=4,decode_fastpath=True,operator_resources=True)
        self.assertNotIn('prefill_qkv_fusion',base.compatibility())
        enabled=replace(base,prefill_qkv_fusion=True)
        self.assertTrue(enabled.compatibility()['prefill_qkv_fusion'])
        with self.assertRaises(ValueError):replace(enabled,operator_resources=False)
        with self.assertRaises(ValueError):validate_model_execution(enabled,{'model_type':'llama'})
        validate_model_execution(enabled,{'model_type':'qwen3'})

    @torch.inference_mode()
    def test_prefill_consumes_query_and_strided_kv_without_duplicate_writes(self):
        model=model_for();a=model.model.layers[1].self_attn
        width=model.config.hidden_size;heads=a.num_heads;dim=a.head_dim
        # Token-major K/V with interleaved layer planes, as in the VMM cache.
        storage=torch.zeros(32,2,3,a.num_kv_heads,dim)
        key=storage[:,0].permute(1,0,2,3);value=storage[:,1].permute(1,0,2,3)
        cache=SimpleNamespace(key=key,value=value,paged=Mock(return_value='paged'),write=Mock())
        q=torch.randn(3,heads,dim);fused=Mock(return_value=q)
        a.prefill_qkv_prepare=fused
        attention=SimpleNamespace(run=Mock(return_value=q))
        x=torch.randn(3,width);positions=torch.tensor([0,17,4095]);slots=torch.tensor([4,8,21])
        a.prefill_chunk(x,1,positions,slots,slots[:0],cache,attention)
        args=fused.call_args.args
        self.assertIs(args[3],positions);self.assertIs(args[4],slots)
        self.assertEqual(args[5].data_ptr(),key[1].data_ptr())
        self.assertEqual(args[5].stride(0),2*3*a.num_kv_heads*dim)
        self.assertEqual(args[6].data_ptr(),value[1].data_ptr())
        self.assertIs(attention.run.call_args.args[0],q)
        cache.write.assert_not_called()

    @torch.inference_mode()
    def test_reference_and_decode_paths_keep_original_execution(self):
        model=model_for();a=model.model.layers[0].self_attn
        a.prefill_qkv_prepare=Mock(side_effect=AssertionError('unexpected fusion'))
        cache=cache_for(model);x=torch.randn(1,model.config.hidden_size)
        slots=torch.tensor([1]);pos=torch.tensor([0])
        a.prefill_chunk(x,0,pos,slots,slots[:0],cache,None)
        a(x,0,pos,slots,slots.view(1,1),torch.ones(1,dtype=torch.long),cache,None)
        a.prefill_qkv_prepare.assert_not_called()


if __name__=='__main__':unittest.main()
