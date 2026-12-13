"""Strict CPU producer tests; no Foundry import or GPU access."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ember.bindings.binding_identity import BindingScope
from ember.research.current_v2_sections import (
    CurrentAllocator, CurrentAttentionNode, CurrentCapturedKernelNode, CurrentRegisteredPullNode,
    CurrentEventNode, CurrentGenerator, CurrentKernelNode, CurrentMemsetNode,
    CurrentOutput, CurrentPushNode, CurrentV2SingleGraph, PushCallNodeSpec,
    GRAPH63_ATTENTION_ABI_SHA256, QUALIFIED_V2_HEADER_SHA256,
    CANDIDATE_V2_NATIVE_SO_SHA256,
    current_capture_abi_identity,
)
from ember.research.current_v2_graph_set import CurrentBucketGraph, CurrentV2GraphSet
from ember.research.graph63_attention_packet import (
    CurrentGraph63AttentionPacket, Graph63PacketLibrary,
)
from ember.research.binding_pipeline import collective_abi_identity
from ember.bindings.collective_binding import PUSH_SYMBOL, PULL_SYMBOL
from ember.bindings.gemm_calls import TensorView
from ember.research.graph_template import Argument, Field, KernelVariant, digest
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement
from ember.research.representative_graph_source import (
    RepresentativeGraphStructure, StructureEdge, StructureNode,
    read_representative_graph,
)
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec
from tests.test_representative_graph_source import binary
from tests import test_push_group_ready as push_fixture
from ember.research.push_group_ready import PushGroupReady


class Provider:
    def allocate(self, spec, scope):
        return Allocation(0x100000, spec.nbytes, object(), scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        pass


class Lease:
    def __init__(self, scope):
        self.scope = scope
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('owner lease expired')


class CurrentV2SectionsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        path = Path(self.temp.name) / 'rank_0'
        path.mkdir()
        (path / 'graph.cugraph').write_bytes(binary())
        self.structure = read_representative_graph(path / 'graph.cugraph', representative_rank=0)
        self.scope = BindingScope(1, 4, 'tp4', 'current-1', 1, 'ctx', 'qualified-v2')
        self.catalog = ResourceCatalog(self.scope).materialize((StorageSpec('out', 64, 'float32'),), Provider())
        self.registry = KernelRegistry(self.scope)
        payload = b'current-compiled-kernel'
        abi = Argument(16, (Field(0, 8, 'resource', 'out', extent=16),
                            Field(8, 4, 'scalar', 'n'), Field(12, 4, 'padding')))
        variant = KernelVariant(hashlib.sha256(payload).hexdigest(), 'current_kernel', digest([asdict(abi)]))
        self.requirement = KernelRequirement('op', (variant,) * 4, (), 'compiler-v1')
        self.function_owner = Lease(self.scope)
        self.registry.register(CurrentKernel('op', self.scope, variant, object(), self.function_owner, (), 'compiler-v1'))
        node = self.structure.nodes[0]
        self.kernel = CurrentKernelNode(0, self.requirement, payload, (abi,), (('n', 4),),
                                        current_launch=node.launch,
                                        current_function_attributes=node.function_attributes)
        self.event = CurrentEventNode(1, 7, 2, self.scope, Lease(self.scope))
        self.output = CurrentOutput(TensorView('out', 0, (1, 4), (4, 1), 'float32'),
                                    6, 1, False, 4, 4, self.scope, Lease(self.scope))
        self.generator = CurrentGenerator(8, 42, 0, self.scope, Lease(self.scope))
        self.allocator = CurrentAllocator(0x200000, 0x10000, 0x201000, 0x201000,
                                          (), self.scope, Lease(self.scope))
        self.plan = CurrentV2SingleGraph(self.structure, self.structure.structural_sha256,
            self.scope, self.catalog, self.registry, (self.kernel,), (self.event,),
            self.output, (self.generator,), self.allocator, 'graph_63', self.output.view)

    def tearDown(self):
        self.temp.cleanup()

    def test_eleven_sections_round_trip_without_archive_inputs(self):
        made = self.plan.produce()
        self.assertEqual(len(made.sections), 11)
        self.assertEqual(struct.unpack_from('<I', made.header, 8)[0], 2)
        kernel = made.sections[1]
        self.assertEqual(struct.unpack_from('<Q', kernel, 36)[0] != 0, True)
        self.assertEqual(struct.unpack_from('<Q', made.sections[4], 0)[0], 0x100000)
        self.assertEqual(struct.unpack_from('<I', made.sections[4], 8)[0], 4)
        self.assertEqual(struct.unpack_from('<iI', kernel, 168 + 8), (7, 2))
        self.assertEqual(struct.unpack('<QQQ', made.sections[7]), (8, 42, 0))
        self.assertEqual(json.loads(made.sections[8])['events'], [])
        self.assertEqual(json.loads(made.sections[9])['tensors'][0]['device_index'], 1)
        path = Path(self.temp.name) / 'rank_1'
        path.mkdir()
        (path / 'current.cugraph').write_bytes(made.to_binary_for_cpu_test())
        reparsed = read_representative_graph(path / 'current.cugraph', representative_rank=1)
        self.assertEqual(reparsed.structural_sha256, self.structure.structural_sha256)

    def test_current_memset_provider_serializes_live_rank_storage(self):
        structure = RepresentativeGraphStructure(
            self.structure.source_sha256,
            (self.structure.nodes[0], StructureNode(2, 1), self.structure.nodes[1]),
            (StructureEdge(0, 2, 0, 0, 0), StructureEdge(2, 1, 0, 0, 0)), b'')

        class SplitProvider(Provider):
            def allocate(self, spec, scope):
                address = 0x100000 if spec.name == 'out' else 0x200000
                return Allocation(address, spec.nbytes, object(), scope)

        catalog = ResourceCatalog(self.scope).materialize((
            StorageSpec('out', 64, 'float32'),
            StorageSpec('scratch', 64, 'uint8')),
            SplitProvider())
        owner = Lease(self.scope)
        memset = CurrentMemsetNode(2, 'scratch', 4, 4, 4, 2, 16, 0,
                                   self.scope, owner)
        plan = replace(self.plan, structure=structure,
                       structural_sha256=structure.structural_sha256,
                       catalog=catalog, memsets=(memset,))
        with self.assertRaisesRegex(ValueError, 'missing or unconsumed'):
            replace(plan, memsets=()).produce()
        made = plan.produce()
        self.assertEqual(struct.unpack_from('<QI4xQQI4xQ', made.sections[1], 168 + 8),
                         (0x200004, 4, 2, 16, 0, 4))
        graph8 = replace(memset, element_size=1, offset=4,
                         width=4, height=1, pitch=0)
        graph8_sections = replace(plan, memsets=(graph8,)).produce()
        self.assertEqual(struct.unpack_from('<QI4xQQI4xQ',
                         graph8_sections.sections[1], 168 + 8),
                         (0x200004, 1, 1, 0, 0, 4))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rank_1'
            path.mkdir()
            (path / 'current.cugraph').write_bytes(made.to_binary_for_cpu_test())
            reparsed = read_representative_graph(path / 'current.cugraph',
                                                 representative_rank=1)
            self.assertEqual(reparsed.structural_sha256, structure.structural_sha256)
        for wrong in (replace(memset, resource='missing'),
                      replace(memset, offset=60),
                      replace(memset, pitch=15),
                      replace(memset, value=2**32),
                      replace(memset, scope=replace(self.scope, generation='old'))):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                replace(plan, memsets=(wrong,)).produce()
        owner.live = False
        with self.assertRaisesRegex(ValueError, 'lease expired'):
            made.require_live()
        owner.live = True
        object.__setattr__(memset, 'width', 2)
        with self.assertRaisesRegex(ValueError, 'memset provider changed'):
            made.require_live()

    def test_two_buckets_reuse_one_current_rank_catalog_and_registry(self):
        first = CurrentBucketGraph(1, self.plan)
        second = CurrentBucketGraph(2, replace(self.plan, topology_key='graph_62'))
        family = CurrentV2GraphSet(self.scope, self.catalog, self.registry,
                                   (first, second), (1, 2))
        made = family.produce()
        self.assertEqual(tuple(size for size, _ in made.buckets), (1, 2))
        self.assertIs(made.for_batch(1).catalog, made.for_batch(2).catalog)
        self.assertIs(made.for_batch(1).registry, made.for_batch(2).registry)
        self.assertEqual(made.for_batch(1).sections[4], made.for_batch(2).sections[4])
        with self.assertRaisesRegex(ValueError, 'missing or extra'):
            replace(family, expected_batches=(1, 2, 3)).produce()
        with self.assertRaisesRegex(ValueError, 'duplicate or foreign'):
            replace(family, buckets=(first, first)).produce()
        foreign = ResourceCatalog(self.scope).materialize(
            (StorageSpec('out', 64, 'float32'),), Provider())
        with self.assertRaisesRegex(ValueError, 'duplicate or foreign'):
            replace(family, buckets=(first, CurrentBucketGraph(2, replace(
                second.graph, catalog=foreign)))).produce()

    def test_current_attention_packet_rechecked_by_section_owner(self):
        payload = bytes(range(256)) + bytes(range(128))
        packet = CurrentGraph63AttentionPacket(
            node_id=0, blob=payload,
            packer=object.__new__(Graph63PacketLibrary),
            held=SimpleNamespace(lease=SimpleNamespace(scope=self.scope)),
            arena=None, wrapper=None, module=None, backend=None, layer=None,
            alibi_lookup=None, query_offset=0, output_offset=0,
            plan=(), tensors=(), scalars=())
        variant = replace(self.requirement.variants[0],
                          abi_sha256=GRAPH63_ATTENTION_ABI_SHA256)
        requirement = KernelRequirement('op', (variant,) * 4, (), 'compiler-v1')
        registry = KernelRegistry(self.scope)
        registry.register(CurrentKernel('op', self.scope, variant, object(),
                                        Lease(self.scope), (), 'compiler-v1'))
        current = CurrentAttentionNode(
            0, requirement, self.kernel.current_binary, packet,
            self.kernel.current_launch, self.kernel.current_function_attributes)
        with patch.object(CurrentGraph63AttentionPacket, 'require_live', return_value=None):
            made = replace(self.plan, registry=registry, kernels=(current,)).produce()
            self.assertEqual(made.sections[4], payload)
            made.require_live()
            object.__setattr__(packet, 'blob', bytes(384))
            with self.assertRaisesRegex(ValueError, 'attention packet changed'):
                made.require_live()
            with self.assertRaisesRegex(ValueError, 'node/ABI/source mismatch'):
                replace(self.plan, registry=registry, kernels=(replace(current,
                    packet=replace(packet, node_id=99)),)).produce()
            with self.assertRaisesRegex(ValueError, 'node/ABI/source mismatch'):
                replace(self.plan, kernels=(replace(current,
                    requirement=self.requirement),)).produce()

    def test_current_operator_capture_bytes_and_owner_are_held(self):
        abi = current_capture_abi_identity('params', (8, 4))
        variant = replace(self.requirement.variants[0], abi_sha256=abi)
        requirement = KernelRequirement('op', (variant,) * 4, (), 'compiler-v1')
        registry = KernelRegistry(self.scope)
        registry.register(CurrentKernel('op', self.scope, variant, object(),
                                        Lease(self.scope), (), 'compiler-v1'))
        capture_owner = Lease(self.scope)
        node = CurrentCapturedKernelNode(
            0, requirement, self.kernel.current_binary,
            (b'12345678', b'abcd'), b'', (), capture_owner,
            self.kernel.current_launch, self.kernel.current_function_attributes)
        made = replace(self.plan, registry=registry, kernels=(node,)).produce()
        self.assertEqual(made.sections[4], b'12345678abcd')
        made.require_live()
        object.__setattr__(node, 'current_arguments', (b'87654321', b'abcd'))
        with self.assertRaisesRegex(ValueError, 'capture bytes changed'):
            made.require_live()
        object.__setattr__(node, 'current_arguments', (b'12345678', b'abcd'))
        capture_owner.live = False
        with self.assertRaisesRegex(ValueError, 'owner lease expired'):
            made.require_live()
        capture_owner.live = True
        with self.assertRaisesRegex(ValueError, 'ABI mismatch'):
            replace(self.plan, kernels=(replace(node, requirement=self.requirement),)).produce()

    def test_registered_pull_requires_current_template_and_registration(self):
        abi = current_capture_abi_identity('params', (104,))
        variant = replace(self.requirement.variants[0], symbol=PULL_SYMBOL, abi_sha256=abi)
        requirement = KernelRequirement('pull', (variant,) * 4, (), 'compiler-v1')
        registry = KernelRegistry(self.scope)
        registry.register(CurrentKernel('pull', self.scope, variant, object(),
                                        Lease(self.scope), (), 'compiler-v1'))
        lease = Lease(self.scope)
        blob = bytes(104)
        checks = []
        def registered(scope, template, node_id, actual):
            lease.require_live(scope)
            if actual != blob:
                raise ValueError('registration packet changed')
            checks.append((template, node_id))
        node = CurrentRegisteredPullNode(0, requirement, self.kernel.current_binary,
            (blob,), b'', (), lease, self.kernel.current_launch,
            self.kernel.current_function_attributes,
            SimpleNamespace(require_registered_pull=registered), self.structure.structural_sha256)
        plan = replace(self.plan, registry=registry, kernels=(node,))
        self.assertEqual(plan.produce().sections[4], blob)
        self.assertEqual(checks, [(self.structure.structural_sha256, 0)])
        with self.assertRaisesRegex(ValueError, 'pull symbol requires'):
            replace(plan, kernels=(replace(node, template_identity='foreign'),)).produce()
        with self.assertRaisesRegex(ValueError, 'registration packet changed'):
            replace(plan, kernels=(replace(node, current_arguments=(b'x' * 104,)),)).produce()
        lease.live = False
        with self.assertRaisesRegex(ValueError, 'owner lease expired'):
            plan.produce()

    def test_versions_missing_nodes_and_old_paths_rejected(self):
        self.assertEqual(len(replace(self.plan,
            so_sha256=CANDIDATE_V2_NATIVE_SO_SHA256).produce().sections), 11)
        for changed in (replace(self.plan, schema_version=2),
                        replace(self.plan, schema_version=True),
                        replace(self.plan, header_sha256='f' * 64),
                        replace(self.plan, so_sha256='f' * 64),
                        replace(self.plan, kernels=()),
                        replace(self.plan, events=()),
                        replace(self.plan, structural_sha256='0' * 64)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                changed.produce()
        self.assertEqual(QUALIFIED_V2_HEADER_SHA256[:8], 'ce44b14b')

    def test_current_abi_and_metadata_rejections(self):
        cases = (
            replace(self.plan, kernels=(replace(self.kernel, current_binary=b'old-archive'),)),
            replace(self.plan, kernels=(replace(self.kernel, scalars=(('n', 4), ('old', 1))),)),
            replace(self.plan, kernels=(replace(self.kernel, current_launch=(2, 1, 1, 1, 1, 1, 0)),)),
            replace(self.plan, kernels=(replace(self.kernel, arguments=(Argument(8, (Field(0, 8, 'resource', 'out', extent=16),)),)),)),
            replace(self.plan, events=(replace(self.event, scope=replace(self.scope, generation='stale')),)),
            replace(self.plan, output=replace(self.output, numel=8)),
            replace(self.plan, output=replace(self.output, element_size=8)),
            replace(self.plan, required_output_view=TensorView('out', 4, (1, 4), (4, 1), 'float32')),
            replace(self.plan, output=replace(self.output, view=TensorView('out', 48, (1, 8), (8, 1), 'float32'), numel=8)),
            replace(self.plan, generators=()),
            replace(self.plan, allocator=replace(self.allocator, start_base_addr=0x202000)),
            replace(self.plan, allocator=replace(self.allocator, events=({'type': 'alloc'},))),
            replace(self.plan, generators=(replace(self.generator, scope=replace(self.scope, generation='stale')),)),
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                case.produce()

    def test_explicit_extra_buffer_and_span_rejection(self):
        current = replace(self.kernel, packing='extra', parameter_spans=((0, 8), (8, 8)))
        made = replace(self.plan, kernels=(current,)).produce()
        self.assertEqual(len(made.sections[4]), 0)
        self.assertEqual(len(made.sections[5]), 16)
        self.assertEqual(struct.unpack_from('<4I', made.sections[1], 128), (0, 2, 0, 16))
        with self.assertRaisesRegex(ValueError, 'extra parameter span'):
            replace(self.plan, kernels=(replace(current, parameter_spans=((0, 8), (4, 8))),)).produce()
        for spans in (((0, 4), (8, 8)), ((0, 8), (8, 4))):
            with self.subTest(spans=spans), self.assertRaisesRegex(ValueError, 'extra parameter span|unconsumed'):
                replace(self.plan, kernels=(replace(current, parameter_spans=spans),)).produce()

    def test_generic_kernel_cannot_bypass_push_gate_or_bind_peer(self):
        original = self.requirement.variants[0]
        push_variant = replace(original, symbol=PUSH_SYMBOL)
        push_requirement = KernelRequirement('op', (push_variant,) * 4, (), 'compiler-v1')
        registry = KernelRegistry(self.scope)
        registry.register(CurrentKernel('op', self.scope, push_variant, object(),
                                        Lease(self.scope), (), 'compiler-v1'))
        with self.assertRaisesRegex(ValueError, 'push symbol requires'):
            replace(self.plan, registry=registry,
                kernels=(replace(self.kernel, requirement=push_requirement),)).produce()

        pull_variant = replace(original, symbol=PULL_SYMBOL)
        pull_requirement = KernelRequirement('pull', (pull_variant,) * 4, (), 'compiler-v1')
        pull_registry = KernelRegistry(self.scope)
        pull_registry.register(CurrentKernel('pull', self.scope, pull_variant,
            object(), Lease(self.scope), (), 'compiler-v1'))
        with self.assertRaisesRegex(ValueError, 'pull symbol requires'):
            replace(self.plan, registry=pull_registry,
                kernels=(replace(self.kernel, requirement=pull_requirement),)).produce()

        peer_arg = Argument(8, (Field(0, 8, 'resource', 'out', owner=2, extent=8),))
        peer_variant = replace(original, abi_sha256=digest([asdict(peer_arg)]))
        peer_requirement = KernelRequirement('op', (peer_variant,) * 4, (), 'compiler-v1')
        registry = KernelRegistry(self.scope)
        registry.register(CurrentKernel('op', self.scope, peer_variant, object(),
                                        Lease(self.scope), (), 'compiler-v1'))
        with self.assertRaisesRegex(ValueError, 'peer resource requires'):
            replace(self.plan, registry=registry,
                kernels=(replace(self.kernel, requirement=peer_requirement,
                    arguments=(peer_arg,), scalars=()),)).produce()

    def test_owner_epoch_rechecked_after_production(self):
        for name in ('event', 'output', 'generator', 'allocator', 'function'):
            with self.subTest(name=name):
                made = self.plan.produce()
                owner = {'event': self.event.owner, 'output': self.output.owner,
                         'generator': self.generator.owner, 'allocator': self.allocator.owner,
                         'function': self.function_owner}[name]
                owner.live = False
                with self.assertRaisesRegex(ValueError, 'lease expired'):
                    made.to_binary_for_cpu_test()
                owner.live = True
        wrong = Lease(replace(self.scope, generation='stale'))
        with self.assertRaisesRegex(ValueError, 'scope'):
            replace(self.plan, output=replace(self.output, owner=wrong)).produce()

    def test_independent_output_view_matches_every_field(self):
        view = self.output.view
        alternatives = (
            replace(view, resource='other'),
            replace(view, offset=4),
            replace(view, shape=(2, 2)),
            replace(view, stride=(8, 1)),
            replace(view, dtype='int32'),
        )
        for wrong in alternatives:
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'required output view'):
                replace(self.plan, required_output_view=wrong).produce()

    def test_graph63_real_structure_missing_current_provider_rejected(self):
        source = Path('experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph')
        if not source.is_file():
            self.skipTest('local read-only graph63 oracle absent')
        graph = read_representative_graph(source, representative_rank=0)
        self.assertEqual((len(graph.nodes), len(graph.edges)), (1095, 1094))
        with self.assertRaisesRegex(ValueError, 'missing or unconsumed current node provider'):
            replace(self.plan, structure=graph, structural_sha256=graph.structural_sha256).produce()

    def test_two_push_nodes_take_current_rank_bytes_only_from_gate(self):
        fixture = push_fixture.PushGroupReadyTest()
        fixture.setUp()
        try:
            first, event = self.structure.nodes
            structure = replace(self.structure,
                nodes=(first, replace(first, id=1), replace(event, id=2)),
                edges=(StructureEdge(0, 1, 0, 0, 0), StructureEdge(1, 2, 1, 0, 1)))
            gate = PushGroupReady(fixture.ranks, group='tp', generation='gen-1',
                compatibility='fixed-fork', template_identity=structure.structural_sha256,
                mode='cpu-test').preflight()
            gate.begin_build()
            payload = b'current-push-binary'
            variant = KernelVariant(hashlib.sha256(payload).hexdigest(), PUSH_SYMBOL,
                                    collective_abi_identity('push'))
            requirement = KernelRequirement('push-op', (variant,) * 4, (), 'push-compiler')
            specs = (PushCallNodeSpec(0, 0, 'push-000'), PushCallNodeSpec(1, 1, 'push-001'))

            def make(rank):
                scope = fixture.ranks[rank].binding.comm.scope
                catalog = ResourceCatalog(scope).materialize((StorageSpec('out', 64, 'float32'),), Provider())
                registry = KernelRegistry(scope)
                registry.register(CurrentKernel('push-op', scope, variant, object(),
                                                Lease(scope), (), 'push-compiler'))
                nodes = tuple(CurrentPushNode(i, requirement, payload, gate, i, f'push-{i:03d}',
                    scope, first.launch, first.function_attributes) for i in range(2))
                output = replace(self.output, scope=scope, owner=Lease(scope))
                generator = replace(self.generator, scope=scope, owner=Lease(scope))
                allocator = replace(self.allocator, scope=scope, owner=Lease(scope))
                event_node = CurrentEventNode(2, 7, 2, scope, Lease(scope))
                plan = CurrentV2SingleGraph(structure, structure.structural_sha256, scope,
                    catalog, registry, nodes, (event_node,), output, (generator,),
                    allocator, 'graph_63', output.view, specs)
                return plan

            plan0, plan1 = make(0), make(1)
            out0, out1 = plan0.produce(), plan1.produce()
            self.assertEqual(out0.sections[4], gate.current_packed(0, 0, 'push-000') +
                             gate.current_packed(0, 1, 'push-001'))
            self.assertEqual(out1.sections[4], gate.current_packed(1, 0, 'push-000') +
                             gate.current_packed(1, 1, 'push-001'))
            self.assertNotEqual(out0.sections[4], out1.sections[4])
            self.assertEqual(struct.unpack_from('<II', out0.sections[3], 8), (80, 80))
            self.assertEqual(struct.unpack_from('<4I', out0.sections[1], 128), (0, 1, 0xffffffff, 0))
            with self.assertRaises(TypeError):
                replace(plan0.kernels[0], packed=out1.sections[4][:80])
            with self.assertRaisesRegex(ValueError, 'node/call/sequence'):
                replace(plan0, kernels=(replace(plan0.kernels[0], sequence=1), plan0.kernels[1])).produce()
            with self.assertRaisesRegex(ValueError, 'scope'):
                replace(plan0, kernels=(replace(plan0.kernels[0],
                    scope=replace(plan0.scope, generation='stale')), plan0.kernels[1])).produce()
            with self.assertRaisesRegex(ValueError, 'required output view'):
                replace(plan0, required_output_view=replace(plan0.output.view, offset=4)).produce()
            with self.assertRaisesRegex(ValueError, 'symbol'):
                wrong = KernelVariant(variant.binary_sha256, 'wrong_push_symbol', variant.abi_sha256)
                bad_registry = KernelRegistry(plan0.scope)
                bad_registry.register(CurrentKernel('push-op', plan0.scope, wrong, object(),
                                                    Lease(plan0.scope), (), 'push-compiler'))
                bad_req = KernelRequirement('push-op', (wrong,) * 4, (), 'push-compiler')
                replace(plan0, registry=bad_registry,
                    kernels=tuple(replace(n, requirement=bad_req) for n in plan0.kernels)).produce()
            with self.assertRaisesRegex(ValueError, 'ABI'):
                wrong = KernelVariant(variant.binary_sha256, PUSH_SYMBOL, 'f' * 64)
                bad_registry = KernelRegistry(plan0.scope)
                bad_registry.register(CurrentKernel('push-op', plan0.scope, wrong, object(),
                                                    Lease(plan0.scope), (), 'push-compiler'))
                bad_req = KernelRequirement('push-op', (wrong,) * 4, (), 'push-compiler')
                replace(plan0, registry=bad_registry,
                    kernels=tuple(replace(n, requirement=bad_req) for n in plan0.kernels)).produce()
            gate.abort('test stop')
            with self.assertRaisesRegex(ValueError, 'begun'):
                out0.to_binary_for_cpu_test()
        finally:
            fixture.tearDown()


if __name__ == '__main__':
    unittest.main()
