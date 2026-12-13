from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace

from ember.bindings.binding_identity import BindingScope
from ember.research.current_v2_sections import (
    CurrentAllocator, CurrentEventNode, CurrentGenerator, CurrentKernelNode,
)
from ember.research.graph63_framework_resources import build_graph63_framework_resources
from ember.research.graph63_rank_preparation import prepare_graph63_rank
from ember.bindings.gemm_calls import TensorView
from ember.research.graph_template import Argument, Field, KernelVariant, digest
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement
from ember.research.representative_graph_source import read_representative_graph
from tests.test_representative_graph_source import binary


def scope(generation='g1', *, rank=1):
    return BindingScope(rank, 4, 'tp4', generation, rank, f'ctx-{rank}', 'qwen3-bf16')


class Storage:
    next_address = 4096
    next_token = 1

    def __init__(self, size):
        self.base = Storage.next_address
        Storage.next_address += ((size + 255) // 256 + 1) * 256
        self.size = size
        self._cdata = Storage.next_token
        Storage.next_token += 1

    def data_ptr(self):
        return self.base

    def nbytes(self):
        return self.size


class Tensor:
    def __init__(self, shape, dtype='bfloat16', storage=None, offset=0,
                 stride=None, device='cpu'):
        self.shape = shape
        self.dtype = 'torch.' + dtype
        self.width = {'bfloat16': 2, 'float32': 4, 'int32': 4, 'int64': 8}[dtype]
        self.offset = offset
        self.steps = stride or self._contiguous(shape)
        extent = self.width * (offset + 1 + sum((n - 1) * s for n, s in zip(shape, self.steps)))
        self.storage = storage or Storage(extent)
        self.device = device

    @staticmethod
    def _contiguous(shape):
        strides = []
        width = 1
        for n in reversed(shape):
            strides.insert(0, width)
            width *= n
        return tuple(strides)

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return self.storage.base + self.offset * self.width

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return self.width

    def stride(self):
        return self.steps


class Model:
    def __init__(self, names):
        self.params = {n: Tensor((8, 8)) for n in names}

    def named_parameters(self):
        return iter(self.params.items())

    def get_parameter(self, name):
        return self.params[name]


class Pin:
    def __init__(self, runner, decode_owner, current_scope):
        self.scope = current_scope
        self.epoch = 7
        self.runner = runner
        self.decode_owner = decode_owner
        self.live = True
        self.checks = 0

    def require_current(self, current_scope, epoch):
        self.checks += 1
        self.scope.require_same(current_scope)
        if not self.live or epoch != self.epoch:
            raise ValueError('owner pin expired')


class Lease:
    def __init__(self, current_scope):
        self.scope = current_scope
        self.live = True

    def require_live(self, current_scope):
        self.scope.require_same(current_scope)
        if not self.live:
            raise ValueError('owner lease expired')


def fixture(*, fused=True, rank=1):
    names = [f'model.layers.{i}.test.weight' for i in range(384)] + ['lm_head.weight']
    model = Model(names + ['model.embed_tokens.weight'])
    keys, values = [], []
    for _ in range(64):
        if fused:
            storage = Storage(4 * 8 * 2 * 2)
            keys.append(Tensor((4, 8), storage=storage))
            values.append(Tensor((4, 8), storage=storage, offset=32))
        else:
            keys.append(Tensor((4, 8)))
            values.append(Tensor((4, 8)))
        # This fixture uses 2-D views below only until the 3-D pool contract.
        keys[-1].shape = (4, 2, 4)
        keys[-1].steps = (8, 4, 1)
        values[-1].shape = (4, 2, 4)
        values[-1].steps = (8, 4, 1)
    pool = SimpleNamespace(start_layer=0, layer_num=64, kv_cache_layout='nhd',
                           is_quantized_kv_cache=False, layer_transfer_counter=None,
                           store_dtype='torch.bfloat16', dtype='torch.bfloat16',
                           k_buffer=keys, v_buffer=values)
    req_pool = SimpleNamespace(req_to_token=Tensor((2, 16), dtype='int32'))
    inputs = SimpleNamespace(input_ids=Tensor((1,), 'int64'),
                             positions=Tensor((1,), 'int64'),
                             req_pool_indices=Tensor((1,), 'int64'),
                             seq_lens=Tensor((1,), 'int64'),
                             out_cache_loc=Tensor((1,), 'int32'))
    backing = Tensor((4, 151936), 'float32')
    inputs.next_token_logits_buffer = backing
    output_owner = SimpleNamespace(_logits_buffers={151936: backing})
    runner = SimpleNamespace(model=model, token_to_kv_pool=pool,
                             req_to_token_pool=req_pool,
                             graph_shared_output=output_owner,
                             model_config=SimpleNamespace(dtype='torch.bfloat16',
                                 hidden_size=5120, vocab_size=151936,
                                 hf_config=SimpleNamespace(model_type='qwen3',
                                                           num_hidden_layers=64)))
    decode_owner = SimpleNamespace(buffers=inputs)
    pin = Pin(runner, decode_owner, scope(rank=rank))
    return names, runner, decode_owner, pin


def build(data, *, rank=1):
    names, runner, decode_owner, pin = data
    return build_graph63_framework_resources(scope(rank=rank), runner=runner,
        decode_owner=decode_owner, pin=pin, weight_names=names, device='cpu')


class Graph63FrameworkResourcesTests(unittest.TestCase):
    def test_current_sources_aliases_output_and_pin(self):
        data = fixture()
        resources = build(data)
        try:
            self.assertEqual(len(resources.catalog.names), 386 + 128 + 1 + 5 + 1)
            self.assertEqual(resources.catalog.resource('kv.v.0').root, 'kv.k.0')
            self.assertEqual(resources.resolve(resources.view('kv.v.0', scope()), scope()),
                             data[1].token_to_kv_pool.v_buffer[0].data_ptr())
            view = resources.output_view(scope())
            self.assertEqual((view.shape, view.stride, view.dtype),
                             ((1, 151936), (151936, 1), 'float32'))
            self.assertEqual(resources.catalog.resolve(view),
                             data[1].graph_shared_output._logits_buffers[151936].data_ptr())
            self.assertGreater(data[3].checks, 0)
        finally:
            resources.close()

    def test_separate_kv_and_changed_tensor_fail(self):
        data = fixture(fused=False)
        resources = build(data)
        try:
            self.assertEqual(resources.catalog.resource('kv.v.0').root, 'kv.v.0')
            data[1].model.params[data[0][0]] = Tensor((8, 8))
            with self.assertRaisesRegex(ValueError, 'changed'):
                resources.catalog.resource('kv.k.0')
        finally:
            resources.close()

    def test_owner_replacement_epoch_and_scope_fail(self):
        for change in (
            lambda d: setattr(d[1], 'model', Model(d[0] + ['model.embed_tokens.weight'])),
            lambda d: setattr(d[1], 'model_config', SimpleNamespace()),
            lambda d: setattr(d[1].model_config, 'vocab_size', 50000),
            lambda d: setattr(d[1].model_config.hf_config, 'num_hidden_layers', 32),
            lambda d: setattr(d[1], 'token_to_kv_pool', object()),
            lambda d: setattr(d[2], 'buffers', object()),
            lambda d: setattr(d[1], 'graph_shared_output', object()),
            lambda d: d[1].graph_shared_output._logits_buffers.update(
                {151936: Tensor((4, 151936), 'float32')}),
            lambda d: setattr(d[3], 'epoch', 8),
            lambda d: setattr(d[3], 'live', False),
        ):
            with self.subTest(change=change):
                data = fixture()
                resources = build(data)
                try:
                    change(data)
                    with self.assertRaises(ValueError):
                        resources.catalog.names
                finally:
                    resources.close()
        data = fixture()
        resources = build(data)
        try:
            with self.assertRaisesRegex(ValueError, 'scope'):
                resources.require_current(scope('g2'))
        finally:
            resources.close()

    def test_missing_name_kv_input_and_wrong_output_owner_fail(self):
        for change in (
            lambda d: d[1].model.params.pop(d[0][0]),
            lambda d: d[1].model.params.pop('model.embed_tokens.weight'),
            lambda d: d[1].token_to_kv_pool.v_buffer.pop(),
            lambda d: setattr(d[1].token_to_kv_pool.k_buffer[0], 'shape', (32,)),
            lambda d: setattr(d[2].buffers, 'positions', None),
            lambda d: setattr(d[2].buffers.next_token_logits_buffer,
                              'steps', (151935, 1)),
            lambda d: d[1].graph_shared_output._logits_buffers.update(
                {151936: Tensor((4, 151936), 'float32')}),
            lambda d: setattr(d[1].token_to_kv_pool, 'layer_transfer_counter', object()),
        ):
            with self.subTest(change=change):
                data = fixture()
                change(data)
                with self.assertRaises(ValueError):
                    build(data)
        data = fixture()
        with self.assertRaisesRegex(ValueError, '385 distinct'):
            build_graph63_framework_resources(scope(), runner=data[1],
                decode_owner=data[2], pin=data[3], weight_names=data[0][:-1],
                device='cpu')

    def test_no_capture_or_forward_is_called(self):
        data = fixture()
        def forbidden(*args, **kwargs):
            raise AssertionError('capture/forward must not run')
        data[1].model.forward = forbidden
        data[1].capture = forbidden
        data[2].capture = forbidden
        resources = build(data)
        resources.close()

    def test_rank_preparation_rejects_incomplete_current_graph(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'graph.cugraph'
            source.write_bytes(binary())
            structure = read_representative_graph(source, representative_rank=0)
            registry = KernelRegistry(scope())
            try:
                with self.assertRaisesRegex(ValueError, 'missing or unconsumed current node provider'):
                    prepare_graph63_rank(scope(), runner=data[1],
                        decode_owner=data[2], pin=data[3], weight_names=data[0],
                        structure=structure, registry=registry, kernels=(),
                        events=(CurrentEventNode(1, 1, 2, scope(), Lease(scope())),),
                        generators=(CurrentGenerator(1, 42, 0, scope(),
                                                     Lease(scope())),),
                        allocator=None,
                        required_output_view=TensorView('output.logits', 0,
                            (1, 151936), (151936, 1), 'float32'), device='cpu')
            finally:
                registry.close()

    def test_four_ranks_bind_current_parameters_and_hold_tensor_owners(self):
        # A synthetic node exercises the real Framework catalog -> Runtime
        # section producer seam. It is not the 1,095-node graph-63 ABI.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rank_0'
            path.mkdir()
            source = path / 'graph.cugraph'
            source.write_bytes(binary())
            structure = read_representative_graph(source, representative_rank=0)

            abi = Argument(24, (
                Field(0, 8, 'resource', 'decode.input_ids', extent=8),
                Field(8, 8, 'resource', 'weight:model.embed_tokens.weight', extent=2),
                Field(16, 8, 'resource', 'output.logits', extent=4),
            ))
            payloads = tuple(f'current-rank-{rank}'.encode() for rank in range(4))
            variants = tuple(KernelVariant(hashlib.sha256(payload).hexdigest(),
                             'current_kernel', digest([asdict(abi)]))
                             for payload in payloads)
            requirement = KernelRequirement('probe', variants, (), 'current-compiler')
            prepared_by_rank, registries, fixtures = [], [], []
            try:
                for rank in range(4):
                    current_scope = scope(rank=rank)
                    data = fixture(rank=rank)
                    fixtures.append(data)
                    registry = KernelRegistry(current_scope)
                    registries.append(registry)
                    registry.register(CurrentKernel('probe', current_scope,
                        variants[rank], object(), Lease(current_scope), (),
                        'current-compiler'))
                    kernel = structure.nodes[0]
                    current_kernel = CurrentKernelNode(0, requirement,
                        payloads[rank], (abi,), (),
                        current_launch=kernel.launch,
                        current_function_attributes=kernel.function_attributes)
                    allocator_base = 0x200000 + rank * 0x100000
                    prepared = prepare_graph63_rank(current_scope,
                        runner=data[1], decode_owner=data[2], pin=data[3],
                        weight_names=data[0], structure=structure,
                        registry=registry, kernels=(current_kernel,),
                        events=(CurrentEventNode(1, rank, 2, current_scope,
                                                 Lease(current_scope)),),
                        generators=(CurrentGenerator(rank, 42 + rank, 0,
                                                     current_scope,
                                                     Lease(current_scope)),),
                        allocator=CurrentAllocator(allocator_base, 0x10000,
                            allocator_base + 0x1000, allocator_base + 0x1000,
                            (), current_scope, Lease(current_scope)),
                        required_output_view=TensorView('output.logits', 0,
                            (1, 151936), (151936, 1), 'float32'),
                        device='cpu')
                    prepared_by_rank.append(prepared)
                    prepared.require_live()
                    made = prepared.sections
                    values = struct.unpack('<QQQ', made.sections[4])
                    self.assertEqual(values, (
                        data[2].buffers.input_ids.data_ptr(),
                        data[1].model.get_parameter(
                            'model.embed_tokens.weight').data_ptr(),
                        data[2].buffers.next_token_logits_buffer.data_ptr(),
                    ))
                    self.assertEqual(json.loads(made.sections[9])['tensors'][0]
                                     ['data_ptr'], values[2])
                    rank_path = Path(root) / f'rank_{rank}'
                    rank_path.mkdir(exist_ok=True)
                    current_file = rank_path / 'current.cugraph'
                    current_file.write_bytes(made.to_binary_for_cpu_test())
                    reread = read_representative_graph(current_file,
                        representative_rank=rank)
                    self.assertEqual(reread.structural_sha256,
                                     structure.structural_sha256)
                self.assertEqual(len({struct.unpack('<Q', item.sections.sections[4][:8])[0]
                                      for item in prepared_by_rank}), 4)
                fixtures[1][1].model.params['model.embed_tokens.weight'] = Tensor((8, 8))
                with self.assertRaisesRegex(ValueError, 'changed'):
                    prepared_by_rank[1].require_live()
                fixtures[2][3].live = False
                with self.assertRaisesRegex(ValueError, 'expired'):
                    prepared_by_rank[2].require_live()
                for rank in (0, 3):
                    prepared_by_rank[rank].require_live()
            finally:
                for registry in registries:
                    registry.close()
                for prepared in prepared_by_rank:
                    prepared.close()


if __name__ == '__main__':
    unittest.main()
