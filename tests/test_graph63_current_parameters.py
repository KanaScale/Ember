"""CPU checks for current-rank call-to-parameter generation."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.current_v2_sections import (
    CurrentAllocator, CurrentEventNode, CurrentGenerator, CurrentOutput,
    CurrentV2SingleGraph,
)
from ember.research.graph63_current_parameters import (
    CurrentCompiledCall, CurrentResourceSlice, NORM_SOURCE_SHA256,
    build_current_parameter_block,
)
from ember.bindings.gemm_calls import TensorView
from ember.research.graph_template import Argument, Field, KernelVariant, digest
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec
from ember.research.representative_graph_source import read_representative_graph
from tests.test_representative_graph_source import binary as tiny_graph_binary


class Owner:
    def __init__(self, scope):
        self.scope = scope
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('current owner expired')


class Provider:
    def __init__(self, addresses):
        self.addresses = addresses

    def allocate(self, spec, scope):
        return Allocation(self.addresses[spec.name], spec.nbytes, object(), scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        pass


def fixture(rank):
    scope = BindingScope(rank, 4, 'tp4', 'current-generation', rank, 'ctx', 'qualified-v2')
    base = 0x100000 + rank * 0x100000
    addresses = {'input': base, 'weight': base + 0x10000,
                 'output': base + 0x20000, 'logits': base + 0x30000}
    specs = (StorageSpec('input', 8, 'int64'),
             StorageSpec('weight', 10240, 'bfloat16'),
             StorageSpec('output', 10240, 'bfloat16'),
             StorageSpec('logits', 16, 'float32'))
    catalog = ResourceCatalog(scope).materialize(specs, Provider(addresses))
    views = {'input_ids': TensorView('input', 0, (1,), (1,), 'int64'),
             'weight': TensorView('weight', 0, (1, 5120), (5120, 1)),
             'output': TensorView('output', 0, (1, 5120), (5120, 1))}
    args = tuple(Argument(8, (Field(0, 8, 'resource', name, extent=nbytes),))
                 for name, nbytes in (('input', 8), ('weight', 10240), ('output', 10240)))
    tail = Argument(8, (Field(0, 8, 'constant', 0),))
    args += (tail, tail)
    binary = b'current-compiled-embedding'
    variant = KernelVariant(hashlib.sha256(binary).hexdigest(),
                            '_vocab_parallel_embedding_kernel',
                            digest([asdict(arg) for arg in args]))
    requirement = KernelRequirement('embedding', (variant,) * 4, (), 'current-compiler')
    registry = KernelRegistry(scope)
    owner = Owner(scope)
    registry.register(CurrentKernel('embedding', scope, variant, object(), owner,
                                    (), 'current-compiler'))
    compiled = CurrentCompiledCall(scope, 1, 'embedding', 7, requirement, binary,
                                   ((3, tail), (4, tail)), (),
                                   (1, 1, 1, 1, 5, 1, 0), (0,) * 6, owner)
    recipe = {'status': 'semantic_source_recipe_only', 'node_id': 1,
              'family': 'embedding', 'call_id': 7,
              'parameter_slots': [{'bytes': 8} for _ in range(5)]}
    return recipe, compiled, views, catalog, registry, owner, addresses


class CurrentParameterTest(unittest.TestCase):
    def test_fixed_flashinfer_norm_abi_from_current_rank_views(self):
        oracle = Path(__file__).resolve().parents[1] / 'experiments/results/h20-2026-11-30-s1-single-bucket-oracle'
        graph = json.loads(next(oracle.glob('graph_63*.json')).read_text())
        for family, node_id, roles in (
                ('rmsnorm', 3, ('input', 'weight', 'output')),
                ('fused_rmsnorm', 13, ('input', 'residual', 'weight'))):
            scope = BindingScope(1, 4, 'tp4', 'current-generation', 1, 'ctx', 'qualified-v2')
            addresses = {name: 0xA00000 + i * 0x10000 for i, name in enumerate(roles)}
            catalog = ResourceCatalog(scope).materialize(tuple(
                StorageSpec(name, 10240, 'bfloat16') for name in roles), Provider(addresses))
            views = {name: TensorView(name, 0, (5120,) if name == 'weight' else (1, 5120),
                                      (1,) if name == 'weight' else (5120, 1)) for name in roles}
            descriptor = lambda name: Argument(16, (
                Field(0, 8, 'resource', name, extent=10240),
                Field(8, 8, 'scalar', 'norm_rows')))
            weight = Argument(8, (Field(0, 8, 'resource', 'weight', extent=10240),))
            rows = Argument(8, (Field(0, 8, 'scalar', 'norm_rows'),))
            eps = Argument(4, (Field(0, 4, 'scalar', 'norm_epsilon_bits'),))
            args = ((descriptor('input'), weight, descriptor('output'), rows, eps)
                    if family == 'rmsnorm' else
                    (descriptor('input'), descriptor('residual'), weight, rows, eps))
            payload = b'current-' + family.encode()
            variant = KernelVariant(hashlib.sha256(payload).hexdigest(),
                                    graph['nodes'][node_id]['params']['function_name'],
                                    digest([asdict(arg) for arg in args]))
            requirement = KernelRequirement(family, (variant,) * 4, (), 'current-compiler')
            registry = KernelRegistry(scope)
            owner = Owner(scope)
            registry.register(CurrentKernel(family, scope, variant, object(), owner,
                                            (), 'current-compiler'))
            compiled = CurrentCompiledCall(scope, node_id, family, node_id, requirement,
                payload, (), (), (1, 1, 1, 1, 1, 1, 0), (0,) * 6, owner,
                NORM_SOURCE_SHA256[family])
            slots = graph['nodes'][node_id]['params']['kernelParams']
            recipe = {'status': 'semantic_source_recipe_only', 'node_id': node_id,
                      'family': family, 'call_id': node_id,
                      'parameter_slots': [{'bytes': s['size']} for s in slots]}
            block = build_current_parameter_block(recipe, compiled,
                pointer_views=views, catalog=catalog, registry=registry,
                norm_epsilon=1e-6)
            descriptor_names = ('input', 'output') if family == 'rmsnorm' else ('input', 'residual')
            for index, name in enumerate(descriptor_names):
                slot = (0, 2)[index] if family == 'rmsnorm' else index
                self.assertEqual(struct.unpack('<QQ', block.blobs[slot]),
                                 (addresses[name], 1))
            self.assertEqual(int.from_bytes(block.blobs[3], 'little'), 1)
            self.assertEqual(block.blobs[4], struct.pack('<f', 1e-6))
            # Oracle verifies layout/scalar semantics only; its addresses are
            # deliberately different and never used as current inputs.
            self.assertEqual(slots[0]['value_hex'][16:32], '0100000000000000')
            self.assertNotEqual(int.from_bytes(block.blobs[0][:8], 'little'),
                                int.from_bytes(bytes.fromhex(slots[0]['value_hex'])[:8], 'little'))
            with self.assertRaisesRegex(ValueError, 'epsilon'):
                build_current_parameter_block(recipe, compiled,
                    pointer_views=views, catalog=catalog, registry=registry,
                    norm_epsilon=float('nan'))
            with self.assertRaisesRegex(ValueError, 'source'):
                build_current_parameter_block(recipe,
                    replace(compiled, operator_source_sha256='different'),
                    pointer_views=views, catalog=catalog, registry=registry,
                    norm_epsilon=1e-6)

    def test_generated_embedding_node_enters_strict_v2_producer(self):
        recipe, compiled, views, catalog, registry, owner, addresses = fixture(0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'rank_0'
            path.mkdir()
            source = path / 'representative.cugraph'
            source.write_bytes(tiny_graph_binary())
            structure = read_representative_graph(source, representative_rank=0)
            kernel = structure.nodes[0]
            compiled = replace(compiled, node_id=0, launch=kernel.launch,
                               function_attributes=kernel.function_attributes)
            recipe = {**recipe, 'node_id': 0}
            block = build_current_parameter_block(recipe, compiled,
                pointer_views=views, catalog=catalog, registry=registry)
            output_view = TensorView('logits', 0, (1, 4), (4, 1), 'float32')
            plan = CurrentV2SingleGraph(
                structure, structure.structural_sha256, compiled.scope,
                catalog, registry, (block.node,),
                (CurrentEventNode(1, 7, 2, compiled.scope, owner),),
                CurrentOutput(output_view, 6, 1, False, 4, 4, compiled.scope, owner),
                (CurrentGenerator(8, 42, 0, compiled.scope, owner),),
                CurrentAllocator(0x700000, 0x10000, 0x701000, 0x701000,
                                 (), compiled.scope, owner),
                'synthetic', output_view)
            sections = plan.produce()
            self.assertEqual(len(sections.sections), 11)
            self.assertEqual(tuple(struct.unpack_from('<Q', sections.sections[4], i * 8)[0]
                                   for i in range(3)),
                             tuple(addresses[name] for name in ('input', 'weight', 'output')))
            block.require_live()

    def test_embedding_uses_each_ranks_current_resources(self):
        first = fixture(0)
        second = fixture(1)
        blocks = [build_current_parameter_block(a, b, pointer_views=c,
                    catalog=d, registry=e) for a, b, c, d, e, _, _ in (first, second)]
        for block, values in zip(blocks, (first[-1], second[-1])):
            self.assertEqual(tuple(int.from_bytes(x, 'little') for x in block.blobs[:3]),
                             tuple(values[name] for name in ('input', 'weight', 'output')))
            self.assertEqual(block.blobs[3:], (bytes(8), bytes(8)))
            block.require_live()
        self.assertNotEqual(blocks[0].blobs, blocks[1].blobs)

    def test_rejects_offline_recipe_missing_role_and_abi_drift(self):
        recipe, compiled, views, catalog, registry, _, _ = fixture(0)
        with self.assertRaisesRegex(ValueError, 'unverified'):
            build_current_parameter_block({**recipe, 'status': 'offline_source_intent_only'},
                compiled, pointer_views=views, catalog=catalog, registry=registry)
        with self.assertRaisesRegex(ValueError, 'pointer role'):
            build_current_parameter_block(recipe, compiled,
                pointer_views={k: v for k, v in views.items() if k != 'output'},
                catalog=catalog, registry=registry)
        bad = replace(compiled, compiler_slots=((3, Argument(4, (Field(0, 4, 'constant', 0),))),
                                                (4, compiled.compiler_slots[1][1])))
        with self.assertRaisesRegex(ValueError, 'wrong size'):
            build_current_parameter_block(recipe, bad, pointer_views=views,
                catalog=catalog, registry=registry)
        attention = replace(compiled, node_id=9, family='attention', compiler_slots=())
        attention_recipe = {'status': 'semantic_source_recipe_only', 'node_id': 9,
            'family': 'attention', 'call_id': 7,
            'parameter_slots': [{'bytes': 384}]}
        with self.assertRaisesRegex(ValueError, 'compiler ABI slot'):
            build_current_parameter_block(attention_recipe, attention,
                pointer_views={}, catalog=catalog, registry=registry)

    def test_stale_owner_and_foreign_rank_rejected(self):
        recipe, compiled, views, catalog, registry, owner, _ = fixture(0)
        block = build_current_parameter_block(recipe, compiled, pointer_views=views,
                                               catalog=catalog, registry=registry)
        owner.live = False
        with self.assertRaisesRegex(ValueError, 'expired'):
            block.require_live()
        other = fixture(1)
        with self.assertRaises(ValueError):
            build_current_parameter_block(recipe, compiled, pointer_views=views,
                catalog=other[3], registry=other[4])

    def test_all_gather_uses_current_multicast_and_signal_resources(self):
        scope = BindingScope(2, 4, 'tp4', 'current-generation', 2, 'ctx', 'qualified-v2')
        addresses = {'local': 0x300000, 'multicast': 0x400000, 'signals': 0x500000}
        catalog = ResourceCatalog(scope).materialize((
            StorageSpec('local', 2560, 'bfloat16'),
            StorageSpec('multicast', 4096, 'uint8'),
            StorageSpec('signals', 4096, 'uint8')), Provider(addresses))
        pointers = {'local_input': TensorView('local', 0, (1, 1280), (1280, 1)),
                    'multicast': CurrentResourceSlice('multicast', 128, 128),
                    'signals': CurrentResourceSlice('signals', 64, 64)}
        args = tuple(Argument(8, (Field(0, 8, 'resource', name,
                                        resource_offset=offset, extent=extent),))
                     for name, offset, extent in (('local', 0, 2560),
                        ('multicast', 128, 128), ('signals', 64, 64)))
        tail = ((3, Argument(4, (Field(0, 4, 'scalar', 'token_count'),))),
                (4, Argument(8, (Field(0, 8, 'constant', 0),))),
                (5, Argument(8, (Field(0, 8, 'constant', 0),))))
        args += tuple(arg for _, arg in tail)
        binary = b'current-compiled-all-gather'
        variant = KernelVariant(hashlib.sha256(binary).hexdigest(),
                                '_all_gather_kernel_inner',
                                digest([asdict(arg) for arg in args]))
        requirement = KernelRequirement('all_gather', (variant,) * 4, (), 'current-compiler')
        registry = KernelRegistry(scope)
        owner = Owner(scope)
        registry.register(CurrentKernel('all_gather', scope, variant, object(), owner,
                                        (), 'current-compiler'))
        compiled = CurrentCompiledCall(scope, 1093, 'all_gather', 9, requirement,
                                       binary, tail, (('token_count', 1),),
                                       (1, 1, 1, 1, 1, 1, 0), (0,) * 6, owner)
        recipe = {'status': 'semantic_source_recipe_only', 'node_id': 1093,
                  'family': 'all_gather', 'call_id': 9,
                  'parameter_slots': [{'bytes': x} for x in (8, 8, 8, 4, 8, 8)]}
        block = build_current_parameter_block(recipe, compiled,
            pointer_views=pointers, catalog=catalog, registry=registry)
        self.assertEqual(tuple(int.from_bytes(x, 'little') for x in block.blobs[:3]),
                         (addresses['local'], addresses['multicast'] + 128,
                          addresses['signals'] + 64))
        self.assertEqual(int.from_bytes(block.blobs[3], 'little'), 1)
        with self.assertRaisesRegex(ValueError, 'range/dtype'):
            build_current_parameter_block(recipe, compiled,
                pointer_views={**pointers, 'signals': CurrentResourceSlice('signals', 4090, 64)},
                catalog=catalog, registry=registry)

    def test_softcap_uses_current_logits_and_output(self):
        scope = BindingScope(3, 4, 'tp4', 'current-generation', 3, 'ctx', 'qualified-v2')
        addresses = {'logits': 0x800000, 'output': 0x900000}
        catalog = ResourceCatalog(scope).materialize((
            StorageSpec('logits', 151936 * 2, 'bfloat16'),
            StorageSpec('output', 151936 * 4, 'float32')), Provider(addresses))
        views = {'logits': TensorView('logits', 0, (1, 151936), (151936, 1)),
                 'output': TensorView('output', 0, (1, 151936),
                                      (151936, 1), 'float32')}
        arg_ptr = lambda name, size: Argument(8, (Field(0, 8, 'resource', name,
                                                        extent=size),))
        tail = ((1, Argument(4, (Field(0, 4, 'scalar', 'ncols'),))),
                (2, Argument(4, (Field(0, 4, 'scalar', 'row_stride'),))),
                (4, Argument(4, (Field(0, 4, 'scalar', 'output_stride'),))),
                (5, Argument(8, (Field(0, 8, 'constant', 0),))),
                (6, Argument(8, (Field(0, 8, 'constant', 0),))))
        args = (arg_ptr('logits', 151936 * 2), tail[0][1], tail[1][1],
                arg_ptr('output', 151936 * 4), *(arg for _, arg in tail[2:]))
        binary = b'current-compiled-softcap'
        variant = KernelVariant(hashlib.sha256(binary).hexdigest(),
                                'softcap_inplace_logits_kernel',
                                digest([asdict(arg) for arg in args]))
        requirement = KernelRequirement('softcap', (variant,) * 4, (), 'current-compiler')
        registry = KernelRegistry(scope)
        owner = Owner(scope)
        registry.register(CurrentKernel('softcap', scope, variant, object(), owner,
                                        (), 'current-compiler'))
        compiled = CurrentCompiledCall(scope, 1094, 'softcap', 10, requirement,
            binary, tail, (('ncols', 151936), ('row_stride', 151936),
                           ('output_stride', 151936)),
            (149, 1, 1, 1, 1, 1, 0), (0,) * 6, owner)
        recipe = {'status': 'semantic_source_recipe_only', 'node_id': 1094,
                  'family': 'softcap', 'call_id': 10,
                  'parameter_slots': [{'bytes': x} for x in (8, 4, 4, 8, 4, 8, 8)]}
        block = build_current_parameter_block(recipe, compiled,
            pointer_views=views, catalog=catalog, registry=registry)
        self.assertEqual(int.from_bytes(block.blobs[0], 'little'), addresses['logits'])
        self.assertEqual(int.from_bytes(block.blobs[3], 'little'), addresses['output'])
        self.assertEqual(int.from_bytes(block.blobs[1], 'little'), 151936)


if __name__ == '__main__':
    unittest.main()
