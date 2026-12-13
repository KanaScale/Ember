"""Real CPU dense forwards, alias poisoning, capacity and graph leases."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import torch.multiprocessing as mp

from ember.resources.activation_arena import ActivationArena, ArenaLinear
from ember.resources.execution_resources import ExecutionResources
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.dense_tp import build_tp_model
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.models.llama import LlamaConfig
from tests.test_resource_schema import scope


class Collective:
    world_size, rank = 1, 0
    def all_reduce(self, value):
        return value
    def linear_reduce(self, value, weight):
        return torch.nn.functional.linear(value, weight)
    def all_gather(self, value):
        return value.unsqueeze(0)
    full_logits = all_gather


def model_for(cls=Qwen3Config, fastpath=True):
    config = cls(48, 32, 64, 3, 4, 2, 8, 1e-6, 10000.0, False, False)
    return build_tp_model(config, Collective(), decode_fastpath=fastpath).eval()


def cache_for(model, dtype=torch.float32):
    c = model.config
    return PagedKVStore(CacheGeometry(c.num_hidden_layers, 8, 4, c.num_key_value_heads, c.head_dim),
                        device='cpu', dtype=dtype)


class ActivationArenaTests(unittest.TestCase):
    def test_tp2_arena_matches_unsharded_oracle(self):
        from safetensors.torch import save_file
        from tests.test_qwen3_tp import compare_rank
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = Qwen3Config(48,32,64,3,4,4,8,1e-6,10000.0,True,False)
            torch.manual_seed(19)
            model = Qwen3ForCausalLM(config)
            (root/'config.json').write_text(json.dumps({'model_type':'qwen3', **asdict(config)}))
            save_file({n:v.detach().contiguous() for n,v in model.named_parameters()}, str(root/'model.safetensors'))
            mp.spawn(compare_rank, args=(2,str(root),str(root/'rendezvous'),True,True), nprocs=2, join=True)

    @torch.inference_mode()
    def test_dense_decode_prefill_and_poison(self):
        torch.set_num_threads(1)
        for cls, fastpath, dtype in ((Qwen3Config, True, torch.float32),
                                    (Qwen3Config, False, torch.float32),
                                    (LlamaConfig, True, torch.bfloat16)):
            with self.subTest(model=cls.__name__, fastpath=fastpath, dtype=dtype):
                torch.manual_seed(81)
                baseline = model_for(cls, fastpath).to(dtype=dtype)
                candidate = copy.deepcopy(baseline)
                arena = ActivationArena(candidate, 8, scope())
                before = {n: p.data_ptr() for n,p in candidate.named_parameters()}
                for batch in (8, 1, 4, 2):
                    for tensor in arena.bound.provider.tensors.values():
                        tensor.fill_(float('nan'))
                    a, b = cache_for(candidate, dtype), cache_for(baseline, dtype)
                    tokens, slots = torch.arange(batch), torch.arange(batch) + 4
                    args = (tokens, torch.zeros(batch, dtype=torch.long), slots, slots[:,None],
                            torch.ones(batch, dtype=torch.long))
                    actual = candidate(*args, a).clone()
                    expected = baseline(*args, b)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(a.key, b.key, rtol=0, atol=0)
                    torch.testing.assert_close(a.value, b.value, rtol=0, atol=0)
                a, b = cache_for(candidate, dtype), cache_for(baseline, dtype)
                tokens, slots = torch.arange(7), torch.arange(7)+4
                for start, end in ((0,3),(3,7)):
                    actual = candidate.prefill_chunk(tokens[start:end], slots[start:end], slots[:start], a, sample=True).clone()
                    expected = baseline.prefill_chunk(tokens[start:end], slots[start:end], slots[:start], b, sample=True)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(a.key, b.key, rtol=0, atol=0)
                torch.testing.assert_close(a.value, b.value, rtol=0, atol=0)
                self.assertEqual(before, {n:p.data_ptr() for n,p in candidate.named_parameters()})
                self.assertEqual(candidate.state_dict().keys(), baseline.state_dict().keys())
                arena.close()
                self.assertFalse(isinstance(candidate.model.layers[0].self_attn.qkv_proj, ArenaLinear))

    @torch.inference_mode()
    def test_biased_projection_and_capacity_never_resize(self):
        model = model_for()
        projection = model.model.layers[0].self_attn.qkv_proj
        projection.bias = torch.nn.Parameter(torch.randn(projection.out_features))
        x = torch.randn(3,32)
        expected = projection(x)
        arena = ActivationArena(model, 4, scope())
        addresses = arena.bound.addresses()
        torch.testing.assert_close(projection(x), expected, rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            projection(torch.randn(5,32))
        self.assertEqual(addresses, arena.bound.addresses())
        arena.close()

    @torch.inference_mode()
    def test_batched_prefill_uses_the_same_arena(self):
        from ember.scheduling.scheduler import ChunkPlan
        from ember.execution.prefill_attention import TorchBatchPrefill
        baseline = model_for()
        candidate = copy.deepcopy(baseline)
        arena = ActivationArena(candidate,8,scope())
        chunks = (ChunkPlan('a',0,(1,2,3),(4,5,6),(),True),
                  ChunkPlan('b',0,(7,8),(12,13),(),True))
        attention = TorchBatchPrefill(chunks,'cpu')
        args = (torch.tensor([1,2,3,7,8]), torch.tensor([0,1,2,0,1]), torch.tensor([4,5,6,12,13]))
        a, b = cache_for(candidate), cache_for(baseline)
        actual = candidate.prefill_batch(*args,a,attention,torch.tensor([2,4])).clone()
        expected = baseline.prefill_batch(*args,b,attention,torch.tensor([2,4]))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(a.key,b.key,rtol=0,atol=0)
        torch.testing.assert_close(a.value,b.value,rtol=0,atol=0)
        arena.close()

    def test_leases_contract_and_physical_accounting(self):
        model = model_for()
        arena = ActivationArena(model, 8, scope())
        resources = ExecutionResources(scope())
        arena.register_resources(resources)
        resources.seal()
        self.assertEqual(resources.memory_report()['storage_bytes'], arena.plan.storage_bytes)
        self.assertEqual(resources.description()['contracts']['activation_arena'], arena.description())
        arena.pin_graph(1)
        arena.pin_graph(8)
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            arena.close()
        arena.unpin_graph(1)
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            arena.close()
        arena.unpin_graph(8)
        resources.close()
        arena.close()

    def test_shared_and_dedicated_use_same_contract_and_kernels(self):
        models = [model_for(), model_for()]
        arenas = [ActivationArena(model,8,scope(),share=share) for model,share in zip(models,(False,True))]
        self.assertEqual(arenas[0].plan.resources, arenas[1].plan.resources)
        self.assertEqual(arenas[0].plan.operations, arenas[1].plan.operations)
        self.assertEqual([type(m) for m,_ in arenas[0].modules], [type(m) for m,_ in arenas[1].modules])
        self.assertGreater(arenas[0].plan.storage_bytes, arenas[1].plan.storage_bytes)
        for arena in arenas:
            arena.close()

    def test_execution_contract_changes_when_lifetime_plan_changes(self):
        from dataclasses import replace
        first = ActivationArena(model_for(), 8, scope())
        second = ActivationArena(model_for(), 8, scope())
        # Identical storage/views, changed operation DAG: must invalidate LOAD.
        second.plan = replace(second.plan, operations=second.plan.operations[:-1])
        contracts = []
        for arena in (first, second):
            resources = ExecutionResources(scope())
            arena.register_resources(resources)
            resources.seal()
            contracts.append(resources.digest)
            resources.close()
            arena.close()
        self.assertNotEqual(*contracts)

    def test_execution_plan_pins_arena_and_releases_after_graphs(self):
        from ember.execution.execution_plan import DecodeExecutionPlan
        from ember.resources.workspace_plan import attention_workspace_plan
        model = model_for()
        arena = ActivationArena(model, 8, scope())
        execution = DecodeExecutionPlan(model, cache_for(model), max_context=8,
            activation_arena=arena, workspace_plan=attention_workspace_plan(()))
        with patch('ember.resources.resource_runtime.workspace_scope', return_value=scope()):
            execution.bind_execution_resources({})
        execution.pin_graph_resources(1)
        self.assertTrue(arena.bound.graph_is_pinned('1'))
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            execution.close_resources()
        execution.unpin_graph_resources(1)
        execution.close_resources()


if __name__ == '__main__':
    unittest.main()
