"""Caller-owned output bindings, lifetime overlap and unchanged compute oracles."""
import copy
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock, patch
import torch
from ember.resources.activation_plan import dense_activation_plan
from ember.resources.activation_arena import ActivationArena, ArenaNorm, ArenaAttention
from ember.models.dense import RMSNorm
from ember.models.dense_tp import FusedRMSNorm
from ember.execution.execution_plan import DecodeExecutionPlan
from ember.execution.prefill_attention import TorchBatchPrefill, PagedChunkAttention
from ember.scheduling.scheduler import ChunkPlan
from ember.distributed.config import ParallelConfig
from ember.resources.workspace_plan import attention_workspace_plan
from tests.test_activation_arena import model_for, cache_for
from tests.test_resource_schema import scope


class CPUNorm:
    """CPU oracle for the same caller-out / in-place interfaces, no CUDA stub imports."""
    contract = {'backend':'cpu-test-oracle'}
    def run(self,out,x,w,eps):
        variance = x.float().pow(2).mean(-1,keepdim=True)
        out.copy_((x.float()*torch.rsqrt(variance+eps)).to(x.dtype)*w)
    def rmsnorm(self,x,w,eps):
        out = torch.empty_like(x);self.run(out,x,w,eps);return out
    def add(self,x,residual,w,eps):
        residual.add_(x);self.run(x,residual,w,eps)


def prepared_model():
    model = model_for()
    model.prepared_norm = CPUNorm()
    model.model.fused = True
    for module in model.modules():
        if isinstance(module,RMSNorm):
            module.__class__ = FusedRMSNorm
            module.prepared = model.prepared_norm
    return model


class OutAttention:
    def __init__(self,inner):
        self.inner,self.outputs = inner,[]
    def run(self,q,cache,*,out=None):
        value = self.inner.run(q,cache)
        if out is None:return value
        self.outputs.append(out.data_ptr())
        out.copy_(value)
        return out


class OperatorResourceTests(unittest.TestCase):
    def test_lifetime_plan_keeps_all_simultaneous_inputs_separate(self):
        config = model_for().config
        plan = dense_activation_plan(config,8,'float32',operator_resources=True)
        assigned = {name:slot for name,slot,_ in plan.bindings}
        first,last = {},{}
        for index,operation in enumerate(plan.operations):
            for use in operation.uses:
                first.setdefault(use.resource,index);last[use.resource] = index
        for a in first:
            for b in first:
                if a!=b and assigned[a]==assigned[b]:
                    self.assertTrue(last[a]<first[b] or last[b]<first[a])
        self.assertNotEqual(assigned['activation.0.qkv'],assigned['activation.0.q_norm'])
        self.assertNotEqual(assigned['activation.0.q_norm'],assigned['activation.0.k_norm'])
        self.assertEqual(plan.description(),json.loads(json.dumps(plan.description())))
        larger = dense_activation_plan(replace(config,num_hidden_layers=12),8,'float32',operator_resources=True)
        self.assertEqual(plan.storage_bytes,larger.storage_bytes)

    @torch.inference_mode()
    def test_original_dense_math_with_poisoned_outputs_and_varying_batches(self):
        torch.set_num_threads(1);torch.manual_seed(81)
        baseline = prepared_model();candidate = copy.deepcopy(baseline)
        arena = ActivationArena(candidate,8,scope(),operator_resources=True)
        addresses = arena.bound.addresses()
        parameters = {n:p.data_ptr() for n,p in candidate.named_parameters()}
        for lengths in ((3,2),(1,),(4,3),(2,1)):
            for storage in arena.bound.provider.tensors.values():storage.fill_(float('nan'))
            chunks,ids,positions,slots,rows = [],[],[],[],[]
            for index,length in enumerate(lengths):
                token = tuple(range(1,length+1));write = tuple(range(4+index*8,4+index*8+length))
                chunks.append(ChunkPlan(str(index),0,token,write,(),True))
                ids.extend(token);positions.extend(range(length));slots.extend(write);rows.append(len(ids)-1)
            a,b = cache_for(candidate),cache_for(baseline)
            backend = OutAttention(TorchBatchPrefill(chunks,'cpu'))
            args = [torch.tensor(x) for x in (ids,positions,slots)]
            expected = baseline.prefill_batch(*args,b,backend,torch.tensor(rows)).clone()
            actual = candidate.prefill_batch(*args,a,backend,torch.tensor(rows)).clone()
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            torch.testing.assert_close(a.key,b.key,rtol=0,atol=0)
            torch.testing.assert_close(a.value,b.value,rtol=0,atol=0)
            self.assertEqual(backend.outputs,[arena.tensors[f'activation.{i}.attention'].data_ptr()
                                               for i in range(candidate.config.num_hidden_layers)])
            self.assertEqual(addresses,arena.bound.addresses())
        self.assertEqual(parameters,{n:p.data_ptr() for n,p in candidate.named_parameters()})
        self.assertEqual(candidate.state_dict().keys(),baseline.state_dict().keys())
        arena.close()
        self.assertFalse(isinstance(candidate.model.layers[0].self_attn,ArenaAttention))
        self.assertFalse(isinstance(candidate.model.layers[0].self_attn.q_norm,ArenaNorm))

    def test_contract_and_graph_leases_share_the_existing_execution_path(self):
        model = prepared_model()
        arena = ActivationArena(model,8,scope(),operator_resources=True)
        from ember.resources.step_resources import StepResources
        step = StepResources(8,8,8,4,scope(),device='cpu')
        execution = DecodeExecutionPlan(model,cache_for(model),max_context=8,
            activation_arena=arena,step_resources=step,workspace_plan=attention_workspace_plan(()))
        with patch('ember.resources.resource_runtime.workspace_scope',return_value=scope()):
            execution.bind_execution_resources({})
        contract = execution.resources.description()['contracts']['operator_resources']
        self.assertEqual(set(contract['outputs']),set(arena.tensors))
        self.assertEqual(contract['workspace_plan_digest'],execution.workspace_plan.digest)
        self.assertEqual(contract['prefill_metadata_bindings']['qo_indptr'],
                         {'resource':'step.metadata.host','field':'qo'})
        execution.pin_graph_resources(4)
        with self.assertRaisesRegex(RuntimeError,'graphs still'):arena.close()
        execution.unpin_graph_resources(4)
        execution.close_resources()

    def test_prefill_passes_the_supplied_output_to_the_same_wrapper(self):
        backend = object.__new__(PagedChunkAttention);backend.wrapper = Mock()
        q,out = torch.zeros(2,4,8),torch.empty(2,4,8)
        backend.wrapper.run.return_value = out
        self.assertIs(backend.run(q,('k','v'),out=out),out)
        backend.wrapper.run.assert_called_once_with(q,('k','v'),out=out)

    def test_default_identity_is_preserved_and_operator_mode_requires_new_save(self):
        base = ParallelConfig('model',world_size=4,decode_fastpath=True)
        enabled = replace(base,operator_resources=True)
        self.assertNotIn('operator_resources',base.compatibility())
        self.assertTrue(enabled.compatibility()['operator_resources'])
        for values in ({'decode_fastpath':False},{'decode_fusion':True},{'attention':'torch'}):
            with self.assertRaisesRegex(ValueError,'operator_resources'):
                replace(enabled,**values)


if __name__=='__main__':unittest.main()
