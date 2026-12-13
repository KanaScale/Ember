"""Packed storage ownership, checkpoint fill, and TP model numerical oracle."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file

from ember.models.dense_tp import allocate_dense_tp, fill_dense_tp_weights, load_dense_tp
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.resources.resource_manifest import Allocation
from ember.resources.resource_runtime import TensorSlotProvider
from ember.resources.execution_resources import ExecutionResources
from ember.distributed.config import ParallelConfig
from tests.test_qwen3_tp import CPUCollective, compare_rank
from tests.test_resource_schema import scope


class AlignedCPUProvider(TensorSlotProvider):
    def __init__(self, device):
        super().__init__('cpu')

    def allocate(self, spec, current):
        base = torch.empty(spec.nbytes + 255, dtype=torch.uint8)
        tensor = base.narrow(0, (-base.data_ptr()) % 256, spec.nbytes)
        self.tensors[spec.name] = tensor
        return Allocation(tensor.data_ptr(), spec.nbytes, tensor, current)


def packed_compare_rank(rank, world, directory, init_file):
    def packed_loader(directory, collective, **kwargs):
        return load_dense_tp(directory, Qwen3Config.from_directory(directory), collective,
                             weight_packing=True, **kwargs)
    with patch('ember.weights.weight_layout.TensorSlotProvider', AlignedCPUProvider), \
         patch('ember.resources.resource_runtime.workspace_scope', scope), \
         patch('tests.test_qwen3_tp.load_qwen3_tp', packed_loader):
        compare_rank(rank, world, directory, init_file, fastpath=True)


def checkpoint(root, tied=False):
    config = Qwen3Config(53, 32, 64, 2, 4, 4, 8, 1e-6, 10000.0, True, tied)
    torch.manual_seed(741)
    model = Qwen3ForCausalLM(config)
    (root/'config.json').write_text(json.dumps({'model_type': 'qwen3', **asdict(config)}))
    save_file({n: v.detach().contiguous() for n, v in model.named_parameters()}, root/'model.safetensors')
    return config


class WeightLayoutTests(unittest.TestCase):
    def test_meta_model_binds_the_same_collective_and_materializes_once(self):
        from ember.models.adapter import Qwen3TPAdapter
        from ember.distributed.collective import Collective
        with tempfile.TemporaryDirectory() as directory, patch('torch.cuda.Stream') as stream:
            root = Path(directory)
            config = checkpoint(root, tied=True)
            options = ParallelConfig(directory, world_size=4, decode_fastpath=True)
            adapter = Qwen3TPAdapter(options)
            collective = Collective(None, 64, topology=(2, 4))
            model = adapter.create_meta_model(collective, torch.float32)
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            self.assertEqual(model.model.embed_tokens.start, 2 * model.lm_head.out_features)
            stream.assert_not_called()
            group = object()
            with patch('torch.distributed.get_rank', side_effect=[0, 2]), \
                 patch('torch.distributed.get_world_size', return_value=4):
                with self.assertRaisesRegex(RuntimeError, 'topology'):
                    collective.bind_group(group)
                collective.bind_group(group)
            stream.assert_called_once()
            self.assertIs(model.lm_head.collective, collective)
            self.assertIs(collective.group, group)
            kwargs = dict(device='cpu', dtype=torch.float32, decode_fastpath=True)
            with patch('ember.models.dense_tp.build_tp_model', side_effect=AssertionError):
                actual = allocate_dense_tp(config, collective, meta_model=model, **kwargs)
            self.assertIs(actual, model)
            fill_dense_tp_weights(root, actual, collective, decode_fastpath=True)
            reference = load_dense_tp(root, config, collective, **kwargs)
            for name, value in actual.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)

    def test_storage_callback_fills_final_parameters_before_eval(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('ember.weights.weight_layout.TensorSlotProvider', AlignedCPUProvider), \
                patch('ember.resources.resource_runtime.workspace_scope', scope):
            root = Path(directory)
            config = checkpoint(root, tied=True)
            collective = CPUCollective(0, 4)
            kwargs = dict(device='cpu', dtype=torch.float32, decode_fastpath=True)
            addresses = []
            def fill(model):
                self.assertTrue(model.training)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                addresses.append([p.data_ptr() for p in model.parameters()])
                fill_dense_tp_weights(root, model, collective, decode_fastpath=True)
            actual = allocate_dense_tp(config, collective, weight_packing=True, on_storage=fill, **kwargs)
            self.assertEqual(addresses, [[p.data_ptr() for p in actual.parameters()]])
            reference = load_dense_tp(root, config, collective, **kwargs)
            for name, value in actual.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)

    def test_checkpoint_aliases_and_graph_lease(self):
        for tied in (False, True):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as directory, \
                 patch('ember.weights.weight_layout.TensorSlotProvider', AlignedCPUProvider), \
                 patch('ember.resources.resource_runtime.workspace_scope', scope):
                root = Path(directory)
                config = checkpoint(root, tied)
                collective = CPUCollective(0, 4)
                kwargs = dict(device='cpu', dtype=torch.float32, decode_fastpath=True)
                model = allocate_dense_tp(config, collective, weight_packing=True, **kwargs)
                pointers = {n: p.data_ptr() for n, p in model.named_parameters()}
                self.assertEqual(len({p.untyped_storage().data_ptr() for p in model.parameters()}), 1)
                self.assertTrue(all(p % 256 == 0 for p in pointers.values()))
                spans = sorted((p.data_ptr(), p.data_ptr()+p.numel()*p.element_size()) for p in model.parameters())
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
                self.assertEqual(model.lm_head.weight is model.model.embed_tokens.weight, tied)
                fill_dense_tp_weights(root, model, collective, decode_fastpath=True)
                self.assertEqual(pointers, {n: p.data_ptr() for n, p in model.named_parameters()})
                reference = load_dense_tp(root, config, collective, **kwargs)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
                json.dumps(model.weight_layout.description())
                resources = ExecutionResources(scope())
                resources.contract('weight_layout', model.weight_layout.description())
                for name, value in model.named_parameters(remove_duplicate=False):
                    resources.tensor('weight:'+name, value, owner='model', content='reload')
                resources.seal()
                resources.publish_ready()
                self.assertEqual(len(resources.roots), 1)
                self.assertEqual(resources.memory_report()['storage_bytes'],
                                 next(model.parameters()).untyped_storage().nbytes())
                self.assertEqual(json.loads(json.dumps(resources.description())), resources.description())
                resources.close()
                model.weight_layout.pin_graph(4)
                with self.assertRaisesRegex(RuntimeError, 'graphs still'):
                    model.weight_layout.close()
                model.weight_layout.unpin_graph(4)
                model.weight_layout.close()

    def test_multistep_tp2_matches_unsharded_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint(root, tied=True)
            mp.spawn(packed_compare_rank, args=(2, directory, str(root/'init')), nprocs=2, join=True)

    def test_archive_option_is_explicit(self):
        config = ParallelConfig('model')
        self.assertNotIn('weight_packing', config.compatibility())
        self.assertTrue(replace(config, weight_packing=True).compatibility()['weight_packing'])


if __name__ == '__main__':
    unittest.main()
