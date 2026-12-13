"""Independent small access schedules and failure cases for resource contracts."""
from dataclasses import replace
from itertools import product
import json
import unittest
from unittest.mock import patch

from ember.bindings.binding_identity import BindingScope
from ember.resources.resource_manifest import Allocation, StorageSpec
from ember.resources.resource_schema import ResourceSpec, ResourceUse, OperationSpec, Requirement
from ember.resources.resource_plan import compile_plan
from ember.resources.resource_runtime import BoundResourceSet, CompletionToken
from ember.resources.workspace_plan import attention_workspace_plan


def resource(name='a', **kwargs):
    return ResourceSpec(name, 'test', StorageSpec(name, 64, 'uint8', alignment=16), **kwargs)


def scope(generation='one'):
    return BindingScope(0, 4, 'group', generation, 0, 'context', 'abi')


class Provider:
    def __init__(self):
        self.owners, self.released = {}, []
        self.count = 0
        self.fail = False

    def allocate(self, spec, current):
        self.count += 1
        owner = object()
        self.owners[spec.name] = owner
        return Allocation(self.count * 4096, spec.nbytes, owner, current)

    def owner(self, name):
        return self.owners[name]

    def initialize(self, spec, allocation, current):
        if self.fail:
            raise RuntimeError('initialization failed')

    def release(self, allocation):
        self.released.append(allocation.address)
        for key, owner in tuple(self.owners.items()):
            if owner is allocation.owner:
                del self.owners[key]


class SchemaTests(unittest.TestCase):
    def test_deterministic_json_without_addresses(self):
        plan = attention_workspace_plan((1, 2, 4), prefill=True)
        encoded = json.dumps(plan.description(), sort_keys=True)
        self.assertEqual(json.loads(encoded), plan.description())
        self.assertEqual(plan.digest, attention_workspace_plan((1, 2, 4), prefill=True).digest)
        self.assertNotIn('context', encoded)
        self.assertNotIn('owner_object', encoded)
        self.assertEqual(plan.storage_bytes, 4 * 128 * 1024**2)

    def test_real_workspace_policies(self):
        buckets = (1, 2, 4, 8, 16, 32, 64)
        for strategy, count in [('dedicated', 8), ('decode-shared', 2), ('all-shared', 1)]:
            plan = attention_workspace_plan(buckets, prefill=True, strategy=strategy)
            self.assertEqual(len(plan.slots), count)
            self.assertEqual(plan.storage_bytes, count * 128 * 1024**2)
        # Fused decode has no decode workspace and offers no such saving.
        self.assertEqual(len(attention_workspace_plan((), prefill=True).slots), 1)

    def test_invalid_declarations_and_cycles(self):
        for specs in [(resource(), resource()),
                      (replace(resource(), storage=StorageSpec('a', 64, 'uint8', alias_of='missing')),),
                      (replace(resource(), kind='external_handle'),)]:
            with self.assertRaises(ValueError):
                compile_plan(specs)
        with self.assertRaises(ValueError):
            compile_plan((resource(),), (OperationSpec('a', after=('b',)), OperationSpec('b', after=('a',))))
        with self.assertRaises(ValueError):
            compile_plan((resource(),), (OperationSpec('a', requires=(Requirement('missing'),)),))

    def test_content_producer_and_alias_consumer(self):
        parent = resource()
        alias = replace(resource('view'), storage=StorageSpec('view', 32, 'uint8', alias_of='a', alias_offset=16))
        write = OperationSpec('write', (ResourceUse('a', 'discard_write', produces='v1'),))
        read = OperationSpec('read', (ResourceUse('view', 'read', reads='v1'),), after=('write',))
        plan = compile_plan((parent, alias), (read, write))
        self.assertEqual(plan.bindings[-1], ('view', 'a', 16))
        overwrite = OperationSpec('overwrite', (ResourceUse('a', 'write', produces='v2'),), after=('write',))
        with self.assertRaisesRegex(ValueError, 'overwritten'):
            compile_plan((parent, alias), (write, overwrite, replace(read, after=('overwrite',))))

    def test_missing_version_range_and_order(self):
        variants = [ResourceUse('a', 'read'), ResourceUse('a', 'read', reads='absent'),
                    ResourceUse('a', 'discard_write', offset=60, nbytes=8, produces='v'),
                    ResourceUse('a', 'discard_write', reads='v', produces='w')]
        for use in variants:
            with self.subTest(use=use), self.assertRaises(ValueError):
                compile_plan((resource(),), (OperationSpec('op', (use,)),))
        with self.assertRaisesRegex(ValueError, 'unordered'):
            compile_plan((resource(),), tuple(OperationSpec(str(i),
                (ResourceUse('a', 'discard_write', produces=str(i)),)) for i in range(2)))

    def test_small_range_conflicts_against_byte_set_oracle(self):
        # Exhaustively compare disjoint writes with a separate byte-set oracle.
        for start_a, start_b, width_a, width_b in product(range(4), range(4), (1, 2), (1, 2)):
            overlap = bool(set(range(start_a, start_a + width_a)) & set(range(start_b, start_b + width_b)))
            ops = (OperationSpec('a', (ResourceUse('a', 'write', start_a, width_a, produces='x'),)),
                   OperationSpec('b', (ResourceUse('a', 'write', start_b, width_b, produces='y'),)))
            if overlap:
                with self.assertRaises(ValueError):
                    compile_plan((resource(),), ops)
            else:
                compile_plan((resource(),), ops)

    def test_cannot_share_opaque_readwrite_or_same_operation(self):
        specs = tuple(resource(name, reuse='scratch', capability='qualified') for name in ('a', 'b'))
        uses = tuple(ResourceUse(name, 'discard_write', produces=name) for name in ('a', 'b'))
        ops = tuple(OperationSpec(name, (use,), serial_domain='serial') for name, use in zip(('a', 'b'), uses))
        self.assertEqual(len(compile_plan(specs, ops, share_scratch=True).slots), 2)
        self.assertEqual(len(compile_plan(specs, ops, share_scratch=True, capabilities=('qualified',)).slots), 1)
        self.assertEqual(len(compile_plan(specs, (OperationSpec('both', uses, serial_domain='serial'),),
                                          share_scratch=True, capabilities=('qualified',)).slots), 2)
        self.assertEqual(len(compile_plan(specs, tuple(replace(o, serial_domain='') for o in ops),
                                          share_scratch=True, capabilities=('qualified',)).slots), 2)

    def test_init_contract_adapts_without_changing_order_or_identity(self):
        from ember.graphs.init_contract import InitContract, InitResource
        contract = InitContract('backend', 2, (InitResource('module', 'load'),
            InitResource('opaque', 'driver-events', ('module',))))
        identity = contract.identity()
        specs, operations = contract.resource_schema()
        plan = compile_plan(specs, operations)
        self.assertEqual(plan.operations[1].after, ('init:module',))
        self.assertEqual(contract.identity(), identity)

    def test_scratch_cannot_claim_to_initialize_exported_contents(self):
        spec = resource(reuse='scratch', capability='backend')
        with self.assertRaisesRegex(ValueError, 'cannot import or export'):
            compile_plan((spec,), (OperationSpec('scratch',
                (ResourceUse('a', 'scratch', produces='v'),)),))
        with self.assertRaisesRegex(ValueError, 'initialization'):
            compile_plan((spec,), (OperationSpec('scratch', (ResourceUse('a','scratch'),)),
                OperationSpec('read', (ResourceUse('a','read',reads='v'),),after=('scratch',))))

    def test_production_sharing_requires_qualified_backend_and_execution(self):
        from ember.resources.workspace_plan import production_workspace_plan, QUALIFIED_SIGNATURE
        buckets = (1, 2, 4, 8, 16, 32, 64)
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
            self.assertEqual(len(production_workspace_plan(buckets,prefill=True,
                signature=QUALIFIED_SIGNATURE).slots), 1)
            self.assertEqual(len(production_workspace_plan(buckets,prefill=True).slots), 8)
            self.assertEqual(len(production_workspace_plan((1,2),prefill=True,
                signature=QUALIFIED_SIGNATURE).slots), 3)
        with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
            self.assertEqual(len(production_workspace_plan(buckets,prefill=True,
                signature=QUALIFIED_SIGNATURE).slots), 8)


class BindingTests(unittest.TestCase):
    def make(self):
        provider = Provider()
        return BoundResourceSet(compile_plan((resource(), resource('b'))), scope(), provider), provider

    def test_lazy_binding_readiness_and_reverse_release(self):
        bound, provider = self.make()
        self.assertEqual(provider.count, 0)
        first, _ = bound.bind('a')
        self.assertIs(bound.bind('a')[0], first)
        bound.require((Requirement('a'),), scope())
        with self.assertRaises(RuntimeError):
            bound.require((Requirement('a', 'content'),), scope())
        bound.publish('a', 'content', scope())
        bound.require((Requirement('a', 'content'),), scope())
        bound.bind('b')
        bound.close()
        bound.close()
        self.assertEqual(provider.released, [8192, 4096])
        with self.assertRaises(RuntimeError):
            bound.bind('a')

    def test_generation_graph_pin_and_pending_access(self):
        bound, provider = self.make()
        bound.bind('a')
        with self.assertRaises(ValueError):
            bound.publish('a', 'content', scope('stale'))
        bound.pin_graph('graph', ('a',))
        with self.assertRaises(RuntimeError):
            bound.close()
        bound.unpin_graph('graph')
        completed = [False]
        bound.submitted(CompletionToken(scope(), 'stream', 0, lambda: completed[0]))
        with self.assertRaises(RuntimeError):
            bound.close()
        with self.assertRaises(RuntimeError):
            bound.submitted(CompletionToken(scope(), 'stream', 1, lambda: True))
        completed[0] = True
        with self.assertRaises(ValueError):
            bound.submitted(CompletionToken(scope(), 'stream', 0, lambda: True))
        bound.close()
        self.assertEqual(provider.released, [4096])

    def test_initialization_failure_releases_only_failed_slot(self):
        bound, provider = self.make()
        bound.bind('a')
        provider.fail = True
        with self.assertRaises(RuntimeError):
            bound.bind('b')
        self.assertEqual(provider.released, [8192])
        self.assertEqual(bound.addresses(), {'a': 4096})
        bound.close()
        self.assertEqual(provider.released, [8192, 4096])

    def test_shared_slots_have_single_owner_and_release(self):
        provider = Provider()
        plan = attention_workspace_plan((1, 2), strategy='decode-shared')
        bound = BoundResourceSet(plan, scope(), provider)
        self.assertIs(bound.bind('decode.1.float')[0], bound.bind('decode.2.float')[0])
        self.assertEqual(provider.count, 1)
        bound.close()
        self.assertEqual(len(provider.released), 1)

    def test_external_owner_and_address_attestation_are_separate_from_content(self):
        spec = ResourceSpec('comm','provider',kind='external_handle',restore_content='external')
        bound = BoundResourceSet(compile_plan((spec,)),scope(),Provider())
        with self.assertRaises(ValueError):
            bound.publish('comm','address',scope())
        owner = object()
        bound.bind_external('comm',owner,scope())
        with self.assertRaises(RuntimeError):
            bound.require((Requirement('comm','group'),),scope())
        bound.publish('comm','group',scope())
        bound.require((Requirement('comm','group'),),scope())
        with self.assertRaises(ValueError):
            bound.bind_external('comm',owner,scope())
        bound.close()

    def test_cross_slot_provider_overlap_is_rejected(self):
        bound, provider = self.make()
        bound.bind('a')
        allocate = provider.allocate
        provider.allocate = lambda spec, scope: replace(allocate(spec,scope),address=4096)
        with self.assertRaisesRegex(ValueError,'overlapping slots'):
            bound.bind('b')
        self.assertEqual(bound.addresses(),{'a':4096})
        bound.close()

    def test_excess_backing_overlap_is_rejected(self):
        bound, provider = self.make()
        allocate = provider.allocate
        provider.allocate = lambda spec, current: replace(allocate(spec,current),nbytes=8192)
        bound.bind('a')
        with self.assertRaisesRegex(ValueError,'overlapping slots'):
            bound.bind('b')  # declared 64-byte views do not overlap; backing does
        bound.close()
        self.assertEqual(provider.released,[8192,4096])

    def test_typed_alias_alignment_is_checked_before_publication(self):
        alias = ResourceSpec('alias','test',StorageSpec('alias',8,'float32',alignment=8192,alias_of='a'))
        provider = Provider()
        bound = BoundResourceSet(compile_plan((resource(),alias)),scope(),provider)
        with self.assertRaisesRegex(ValueError,'alignment'):
            bound.bind('alias')
        self.assertEqual(bound.addresses(),{})
        self.assertEqual(provider.released,[4096])
        bound.close()


if __name__ == '__main__':
    unittest.main()
