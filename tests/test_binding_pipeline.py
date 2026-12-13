from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.binding_pipeline import (CollectiveNode, CopyRecipe, EventRecipe,
    LocalMaterialization, MemsetRecipe, OutputRecipe, ProgramTemplate,
    bind_program, collective_abi_identity, require_group_ready, read_shared_program, write_shared_program)
from ember.bindings.binding_provenance import SourceRecord, validate_sources
from ember.bindings.collective_binding import (COMMUNICATOR_SOURCE_SHA256, PULL_SYMBOL,
    CollectiveBinding, CollectiveRecipe, CommunicatorResources, PeerRegion)
from ember.bindings.gemm_calls import TensorView
from ember.research.graph_template import Argument, Edge, Field, GraphTemplate, KernelNode, KernelSpec, KernelVariant
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement
from ember.resources.resource_manifest import ResourceCatalog, StorageSpec
from tests.test_collective_binding import Lease, Provider, Registrar


class CPUBackend:
    mode = 'cpu-test'

    def __init__(self):
        self.created = self.destroyed = self.rolled_back = 0
        self.fail = False

    def materialize(self, plan):
        plan.require_live()
        self.created += 1
        if self.fail:
            raise RuntimeError('partial graph creation')
        return object()

    def destroy(self, owner):
        self.destroyed += 1

    def rollback(self):
        self.rolled_back += 1


def template():
    x, y = (TensorView(n, 0, (16,), (1,)) for n in ('x', 'y'))
    args = (Argument(8, (Field(0, 8, 'resource', 'x', extent=32),)),
            Argument(8, (Field(0, 8, 'resource', 'y', extent=32),)))
    abi = KernelSpec('compute', args, ()).abi_sha256
    variants = tuple(KernelVariant(f'{r+1:064x}', f'compute_rank{r}', abi) for r in range(4))
    compute = KernelSpec('compute', args, variants)
    communication = KernelRequirement('collective', tuple(KernelVariant(f'{r+11:064x}', PULL_SYMBOL,
        collective_abi_identity('pull')) for r in range(4)), compiler_identity='pinned')
    graph = GraphTemplate('cpu-integration', 4, 'pinned', (compute,),
                          (KernelNode(0, 'compute', (1, 1, 1), (32, 1, 1)),), (), ('reduce',))
    return ProgramTemplate(graph, (('compute', 'pinned'),),
        (MemsetRecipe(1, x), CopyRecipe(2, x, y), EventRecipe(3, 'complete', 'record', 2),
         EventRecipe(4, 'complete', 'wait', 2),
         CollectiveNode(5, 'reduce', 'pull', communication, (1, 1, 1), (32, 1, 1))),
        tuple(Edge(i, i+1) for i in range(5)), (OutputRecipe('logits', y),))


class BindingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.cleanups = []
        self.program = template()

    def tearDown(self):
        for fn in reversed(self.cleanups):
            fn()

    def local(self, rank, program=None, *, collective_nbytes=32, separate_catalog=False):
        program = program or self.program
        scope = BindingScope(rank, 4, 'group', 'fresh-epoch', rank, f'context-{rank}', 'pinned')
        provider = Provider({'x': 0x40000000+rank*0x100000, 'y': 0x40010000+rank*0x100000})
        catalog = ResourceCatalog(scope).materialize((StorageSpec('x', 32, 'bfloat16'),
                                                     StorageSpec('y', 32, 'bfloat16')), provider)
        self.cleanups.append(catalog.close)
        registry = KernelRegistry(scope)
        self.cleanups.append(registry.close)
        spec = program.kernels.kernels[0]
        registry.register(CurrentKernel(spec.name, scope, spec.variants[rank], object(), object(), compiler_identity='pinned'))
        req = program.auxiliary[-1].requirement
        registry.register(CurrentKernel(req.key, scope, req.variants[rank], object(), object(), compiler_identity='pinned'))
        comm = CommunicatorResources(scope, COMMUNICATOR_SOURCE_SHA256, Lease(scope), True,
            table=PeerRegion(rank, 0x80000000+rank*0x1000, 32), table_rows=1,
            semaphores=tuple(PeerRegion(r, 0x90000000+r*0x1000, 4096) for r in range(4)),
            pull_buffers=tuple(PeerRegion(r, 0xa0000000+r*0x1000, 4096) for r in range(4)))
        view = TensorView('y', 0, (collective_nbytes//2,), (1,))
        recipe = CollectiveRecipe('reduce', 0, 'pull', view, view, collective_nbytes, 0)
        communication_catalog = catalog
        if separate_catalog:
            communication_catalog = ResourceCatalog(scope).materialize(
                (StorageSpec('y', 32, 'bfloat16'),), Provider({'y': 0xc0010000}))
            self.cleanups.append(communication_catalog.close)
        binding = CollectiveBinding((recipe,), communication_catalog, comm, Registrar()).prepare()
        self.cleanups.append(lambda: binding.close(drained=True))
        sources = (SourceRecord('template', 'public_recipe', program.identity),)
        plan = bind_program(program, catalog, registry, collective=binding,
                            sources=sources, source_roots=('template',))
        local = LocalMaterialization(plan)
        self.cleanups.append(lambda: local.close(drained=True))
        return local

    def test_shared_template_binds_current_rank_full_cpu_plan(self):
        locals_ = [self.local(r).materialize(CPUBackend()) for r in range(4)]
        result = require_group_ready(locals_, mode='cpu-test')
        self.assertEqual(result['ranks'], [0, 1, 2, 3])
        self.assertEqual(result['mode'], 'cpu-test')
        self.assertNotEqual(locals_[0].plan.kernels.nodes[0].arguments,
                            locals_[1].plan.kernels.nodes[0].arguments)
        self.assertNotEqual(locals_[0].plan.auxiliary[-1]['arguments'],
                            locals_[1].plan.auxiliary[-1]['arguments'])
        self.assertEqual(locals_[1].plan.outputs[0]['device'], 1)
        self.assertEqual(locals_[1].plan.functions[0].variant.symbol, 'compute_rank1')
        self.assertEqual(len(locals_[0].plan.program.edges), 5)
        with self.assertRaises(ValueError):
            require_group_ready(locals_, mode='cuda')

    def test_new_producer_reads_only_one_shared_recipe_and_no_rank_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'program.json'
            write_shared_program(self.program, path)
            self.assertEqual(list(root.iterdir()), [path])
            restored = read_shared_program(path)
            self.assertEqual(restored.identity, self.program.identity)
            self.assertEqual(self.local(1, restored).plan.program.identity, restored.identity)
            with self.assertRaises(FileExistsError): write_shared_program(self.program, path)
            doc = json.loads(path.read_text())
            doc['auxiliary'][0]['fields']['value'] = 1
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                ProgramTemplate.from_document(doc)
            doc = self.program.document(); doc['version'] = 2
            with self.assertRaises(ValueError): ProgramTemplate.from_document(doc)

    def test_group_rejects_missing_duplicate_unmaterialized_and_stale_resources(self):
        values = [self.local(r) for r in range(4)]
        with self.assertRaises(ValueError): require_group_ready(values, mode='cpu-test')
        for value in values: value.materialize(CPUBackend())
        for bad in (values[:3], (values[0], values[0], *values[2:])):
            with self.assertRaises(ValueError): require_group_ready(bad, mode='cpu-test')
        values[1].plan.catalog.close()
        with self.assertRaises(ValueError): require_group_ready(values, mode='cpu-test')

    def test_backend_failure_rolls_back_and_drain_is_explicit(self):
        local = self.local(0)
        backend = CPUBackend(); backend.fail = True
        with self.assertRaises(RuntimeError): local.materialize(backend)
        self.assertEqual((local.state, backend.rolled_back), ('failed', 1))
        with self.assertRaises(ValueError): local.materialize(CPUBackend())
        other = self.local(1).materialize(CPUBackend())
        with self.assertRaises(ValueError): other.close()
        other.close(drained=True)
        self.assertEqual(other.state, 'closed')

    def test_full_dag_and_metadata_rejection(self):
        p = self.program
        cases = [replace(p, extra_edges=p.extra_edges+(Edge(5, 0),)),
                 replace(p, extra_edges=p.extra_edges[:3]+p.extra_edges[4:]),
                 replace(p, auxiliary=(replace(p.auxiliary[0], value=256), *p.auxiliary[1:])),
                 replace(p, outputs=p.outputs*2),
                 replace(p, auxiliary=(*p.auxiliary[:-1], replace(p.auxiliary[-1], call_id='other')))]
        for bad in cases:
            with self.subTest(program=bad), self.assertRaises(ValueError): bad.validate()
        # PDL edge metadata must affect shared identity and survive binding.
        changed = replace(p, extra_edges=(Edge(0, 1, 1, 0, 1), *p.extra_edges[1:]))
        self.assertNotEqual(changed.identity, p.identity)
        self.assertEqual(self.local(0, changed).plan.program.edges[0].type, 1)

    def test_failed_backend_cleanup_remains_retryable(self):
        local = self.local(0)
        backend = CPUBackend(); backend.fail = True
        def fail_cleanup():
            backend.rolled_back += 1
            raise RuntimeError('rollback unavailable')
        backend.rollback = fail_cleanup
        with self.assertRaises(ExceptionGroup): local.materialize(backend)
        self.assertEqual(local.state, 'failed')
        backend.rollback = lambda: setattr(backend, 'rolled_back', backend.rolled_back+1)
        local.close()
        self.assertEqual(backend.rolled_back, 2)
        self.assertEqual(local.state, 'closed')

    def test_pull_launch_is_bound_to_semaphore_capacity(self):
        p = replace(self.program, auxiliary=(*self.program.auxiliary[:-1],
            replace(self.program.auxiliary[-1], grid=(64, 1, 1))))
        with self.assertRaisesRegex(ValueError, 'capacity'): self.local(0, p)

    def test_collective_recipe_must_match_across_ranks(self):
        values = [self.local(r, collective_nbytes=16 if r == 1 else 32).materialize(CPUBackend())
                  for r in range(4)]
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            require_group_ready(values, mode='cpu-test')

    def test_same_scope_does_not_make_different_allocations_equivalent(self):
        with self.assertRaisesRegex(ValueError, 'resource catalog'):
            self.local(0, separate_catalog=True)

    def test_failed_destroy_invalidates_ready_and_can_retry(self):
        values = [self.local(r).materialize(CPUBackend()) for r in range(4)]
        require_group_ready(values, mode='cpu-test')
        backend = values[0].backend
        def failure(owner): raise RuntimeError('destroy failed')
        backend.destroy = failure
        with self.assertRaises(RuntimeError): values[0].close(drained=True)
        with self.assertRaises(ValueError): require_group_ready(values, mode='cpu-test')
        backend.destroy = lambda owner: None
        values[0].close(drained=True)
        self.assertEqual(values[0].state, 'closed')

    def test_legacy_or_missing_lineage_is_rejected(self):
        records = (SourceRecord('template', 'public_recipe', 'a'*64, ('old',)),
                   SourceRecord('old', 'representative_capture', 'b'*64, rank=1))
        with self.assertRaises(ValueError):
            validate_sources(records, ('template',), representative_rank=0, world_size=4)
        for kind in ('legacy_capture', 'unknown'):
            with self.assertRaises(ValueError):
                validate_sources((SourceRecord('x', kind, 'a'*64),), ('x',), representative_rank=0, world_size=4)
        for parents in (('missing',), ('template',)):
            with self.assertRaises(ValueError):
                validate_sources((SourceRecord('template', 'public_recipe', 'a'*64, parents),),
                                 ('template',), representative_rank=0, world_size=4)


if __name__ == '__main__':
    unittest.main()
