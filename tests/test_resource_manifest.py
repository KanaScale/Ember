import unittest
from dataclasses import FrozenInstanceError, replace

from ember.bindings.binding_identity import BindingScope
from ember.bindings.gemm_calls import GemmCall, MatrixView, TensorView
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec


def scope(rank=1, generation='fresh'):
    return BindingScope(rank, 4, 'tp4', generation, rank, f'ctx-{rank}', 'model-v1')


class Provider:
    def __init__(self, addresses=None, fail_init=None, wrong_scope=None):
        self.addresses = addresses or {}
        self.fail_init = fail_init
        self.wrong_scope = wrong_scope
        self.events = []
        self.leases = []
        self.fail_release = set()

    def allocate(self, spec, current):
        self.events.append(('allocate', spec.name))
        allocation = Allocation(self.addresses.get(spec.name, (len(self.leases) + 1) * 4096),
                                spec.nbytes, spec.name, self.wrong_scope or current)
        self.leases.append(allocation)
        return allocation

    def initialize(self, spec, allocation, current):
        self.events.append(('initialize', spec.name))
        if spec.name == self.fail_init:
            raise RuntimeError('initialization failed')

    def release(self, allocation):
        self.events.append(('release', allocation.owner))
        if allocation.owner in self.fail_release:
            raise RuntimeError('release failed')


class ResourceManifestTests(unittest.TestCase):
    def test_current_resources_resolve_existing_gemm_views(self):
        call = GemmCall(MatrixView('input', 0, (3, 4), (4, 1)),
                        MatrixView('weight', 0, (4, 2), (1, 4)),
                        MatrixView('output', 0, (3, 2), (2, 1)))
        specs = [StorageSpec(v.resource, v.bytes_required, v.dtype) for v in call.views]
        provider = Provider()
        catalog = ResourceCatalog(scope()).materialize(specs, provider)
        self.assertEqual(tuple(catalog.resolve(v) for v in call.views), (4096, 8192, 12288))
        self.assertEqual(catalog.resolve(call.output, access='write'), 12288)
        self.assertEqual(catalog.names, ('input', 'weight', 'output'))
        self.assertTrue(catalog.resource('input').initialized)
        catalog.close()
        self.assertEqual(provider.events[-3:], [('release', 'output'), ('release', 'weight'), ('release', 'input')])

    def test_alias_dag_materializes_once_and_typed_views_are_explicit(self):
        specs = [StorageSpec('nested', 16, 'bfloat16', alias_of='typed', alias_offset=8),
                 StorageSpec('typed', 32, 'bfloat16', alias_of='arena', alias_offset=64),
                 StorageSpec('arena', 256, 'opaque', alignment=64, initialization='workspace')]
        provider = Provider()
        catalog = ResourceCatalog(scope()).materialize(specs, provider)
        self.assertEqual(catalog.resolve(TensorView('nested', 0, (8,), (1,))), 4096 + 72)
        self.assertEqual(catalog.resource('nested').root, 'arena')
        self.assertEqual(len(provider.leases), 1)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            catalog.resolve(TensorView('arena', 0, (8,), (1,)))
        catalog.close()
        self.assertEqual(provider.events.count(('release', 'arena')), 1)

    def test_readonly_snapshot_and_scope(self):
        catalog = ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16')], Provider())
        with self.assertRaises(FrozenInstanceError):
            catalog.resource('a').address = 1
        with self.assertRaises(AttributeError):
            catalog.scope = scope(2)
        catalog.close()

    def test_current_scope_required_from_provider(self):
        current = scope()
        for bad in (None, replace(current, rank=2), replace(current, device=0),
                    replace(current, context='other'), replace(current, generation='old'),
                    replace(current, group='other'), replace(current, compatibility='other')):
            with self.subTest(bad=bad):
                provider = Provider()
                original = provider.allocate
                provider.allocate = lambda s, c: replace(original(s, c), scope=bad)
                catalog = ResourceCatalog(current)
                with self.assertRaises(ValueError):
                    catalog.materialize([StorageSpec('a', 16, 'bfloat16')], provider)
                self.assertEqual(provider.events[-1], ('release', 'a'))
                self.assertEqual(catalog.state, 'closed')

    def test_stale_scope_and_closed_catalog_rejected(self):
        catalog = ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16')], Provider())
        with self.assertRaises(ValueError):
            catalog.require_live(scope(generation='old'))
        catalog.close()
        for operation in (lambda: catalog.resource('a'), lambda: catalog.resolve(TensorView('a', 0, (1,), (1,))),
                          lambda: catalog.require_live(scope()),
                          lambda: catalog.materialize([], Provider())):
            with self.assertRaises(ValueError):
                operation()
        catalog.close()

    def test_alias_errors_fail_before_any_provider_call(self):
        cases = [
            [StorageSpec('a', 16, 'bfloat16'), StorageSpec('a', 16, 'bfloat16')],
            [StorageSpec('a', 16, 'bfloat16', alias_of='missing')],
            [StorageSpec('a', 16, 'bfloat16', alias_of='b'), StorageSpec('b', 16, 'bfloat16', alias_of='a')],
            [StorageSpec('a', 16, 'bfloat16'), StorageSpec('b', 16, 'bfloat16', alias_of='a', alias_offset=2)],
            [StorageSpec('a', 16, 'float32'), StorageSpec('b', 8, 'bfloat16', alias_of='a')],
            [StorageSpec('a', 16, 'uint8'), StorageSpec('b', 8, 'bfloat16', alias_of='a', alias_offset=1)],
        ]
        for specs in cases:
            with self.subTest(specs=specs):
                provider = Provider()
                with self.assertRaises(ValueError):
                    ResourceCatalog(scope()).materialize(specs, provider)
                self.assertEqual(provider.events, [])

    def test_invalid_declarations(self):
        spec = StorageSpec('a', 16, 'bfloat16')
        changes = [dict(name=''), dict(nbytes=True), dict(nbytes=0), dict(nbytes=15),
                   dict(dtype='float16'), dict(alignment=3), dict(alignment=True),
                   dict(initialization='capture'), dict(initialization=[]), dict(alias_offset=1),
                   dict(alias_of='a'), dict(alias_of='b', initialization='zero')]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(spec, **change).validate()

    def test_allocation_validation_and_overlap_roll_back(self):
        for bad in (dict(address=0), dict(address=True), dict(address=4097),
                    dict(address=2**64 - 4), dict(nbytes=2), dict(owner=None)):
            with self.subTest(bad=bad):
                provider = Provider()
                original = provider.allocate
                provider.allocate = lambda s, c: replace(original(s, c), **bad)
                with self.assertRaises(ValueError):
                    ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16')], provider)
                self.assertEqual(provider.events[-1][0], 'release')
        provider = Provider(addresses={'a': 4096, 'b': 4104})
        with self.assertRaisesRegex(ValueError, 'overlap'):
            ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16'),
                                                  StorageSpec('b', 16, 'bfloat16')], provider)
        self.assertEqual(provider.events[-2:], [('release', 'b'), ('release', 'a')])

    def test_reused_lease_is_released_once(self):
        provider = Provider()
        original = provider.allocate
        lease = original(StorageSpec('a', 16, 'bfloat16'), scope())
        provider.allocate = lambda spec, current: lease
        with self.assertRaisesRegex(ValueError, 'same Allocation'):
            ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16'),
                                                  StorageSpec('b', 16, 'bfloat16')], provider)
        self.assertEqual(provider.events.count(('release', 'a')), 1)

    def test_failed_initialization_does_not_publish_resources(self):
        provider = Provider(fail_init='b')
        catalog = ResourceCatalog(scope())
        with self.assertRaisesRegex(RuntimeError, 'initialization'):
            catalog.materialize([StorageSpec('a', 16, 'bfloat16'),
                                 StorageSpec('b', 16, 'bfloat16')], provider)
        self.assertEqual(provider.events[-2:], [('release', 'b'), ('release', 'a')])
        with self.assertRaises(ValueError):
            catalog.resource('a')
        with self.assertRaises(ValueError):
            catalog.materialize([], provider)

    def test_initialize_wrong_return_is_not_silently_accepted(self):
        provider = Provider()
        provider.initialize = lambda *args: False
        with self.assertRaisesRegex(ValueError, 'initialize'):
            ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16')], provider)
        self.assertEqual(provider.events[-1], ('release', 'a'))

    def test_cleanup_attempts_all_and_retries_only_failed_leases(self):
        provider = Provider()
        catalog = ResourceCatalog(scope()).materialize([StorageSpec('a', 16, 'bfloat16'),
                                                       StorageSpec('b', 16, 'bfloat16')], provider)
        provider.fail_release.add('b')
        with self.assertRaises(ExceptionGroup):
            catalog.close()
        self.assertEqual(provider.events[-2:], [('release', 'b'), ('release', 'a')])
        with self.assertRaises(ValueError):
            catalog.resource('a')
        provider.fail_release.clear()
        catalog.close()
        catalog.close()
        self.assertEqual(provider.events.count(('release', 'a')), 1)
        self.assertEqual(provider.events.count(('release', 'b')), 2)

    def test_initialization_and_rollback_errors_are_preserved(self):
        provider = Provider(fail_init='b')
        provider.fail_release.add('a')
        catalog = ResourceCatalog(scope())
        with self.assertRaises(ExceptionGroup) as context:
            catalog.materialize([StorageSpec('a', 16, 'bfloat16'), StorageSpec('b', 16, 'bfloat16')], provider)
        self.assertEqual(len(context.exception.exceptions), 2)
        provider.fail_release.clear()
        catalog.close()
        self.assertEqual(provider.events.count(('release', 'b')), 1)

    def test_view_dtype_extent_alignment_and_write_overlap(self):
        catalog = ResourceCatalog(scope()).materialize([StorageSpec('a', 32, 'bfloat16')], Provider())
        bad = [TensorView('missing', 0, (1,), (1,)), TensorView('a', 0, (2,), (1,), 'float32'),
               TensorView('a', 1, (1,), (1,)), TensorView('a', 0, (5,), (4,))]
        for view in bad:
            with self.subTest(view=view), self.assertRaises(ValueError):
                catalog.resolve(view)
        overlap = TensorView('a', 0, (2, 2), (1, 1))
        self.assertEqual(catalog.resolve(overlap), 4096)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            catalog.resolve(overlap, access='write')
        self.assertEqual(catalog.resolve(TensorView('a', 0, (2, 3), (1, 4)), access='readwrite'), 4096)
        with self.assertRaises(ValueError):
            catalog.resolve(overlap, access='execute')
        catalog.close()

    def test_cannot_resolve_half_initialized_catalog(self):
        provider = Provider()
        catalog = ResourceCatalog(scope())
        observed = []
        def initialize(spec, allocation, current):
            with self.assertRaises(ValueError):
                catalog.resource(spec.name)
            with self.assertRaises(ValueError):
                catalog.close()
            observed.append(spec.name)
        provider.initialize = initialize
        catalog.materialize([StorageSpec('a', 16, 'bfloat16')], provider)
        self.assertEqual(observed, ['a'])
        catalog.close()

    def test_new_generation_with_reused_address_cannot_use_old_catalog(self):
        old = ResourceCatalog(scope(generation='old')).materialize(
            [StorageSpec('a', 16, 'bfloat16')], Provider())
        old_address = old.resolve(TensorView('a', 0, (8,), (1,)))
        old.close()
        fresh = ResourceCatalog(scope(generation='new')).materialize(
            [StorageSpec('a', 16, 'bfloat16')], Provider())
        self.assertEqual(old_address, fresh.resolve(TensorView('a', 0, (8,), (1,))))
        with self.assertRaises(ValueError):
            old.require_live(fresh.scope)
        with self.assertRaises(ValueError):
            fresh.require_live(scope(generation='old'))
        fresh.close()


if __name__ == '__main__':
    unittest.main()
