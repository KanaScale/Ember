from dataclasses import replace
import gc
import unittest
import weakref

from ember.bindings.binding_identity import BindingScope
from ember.research.graph_template import Argument, Field, KernelSpec, KernelVariant
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement


def scope(rank=1):
    return BindingScope(rank, 4, 'tp-group', 'epoch-1', rank, f'context-{rank}', 'build-A')


def variants(abi='a' * 64):
    return tuple(KernelVariant(str(i + 1) * 64, 'embedding', abi) for i in range(4))


def requirement(**changes):
    return replace(KernelRequirement('embedding', variants(), compiler_identity='compiler-A'), **changes)


def current(local_scope=None, **changes):
    local_scope = local_scope or scope()
    return replace(CurrentKernel('embedding', local_scope, variants()[local_scope.rank],
                                 123, object(), compiler_identity='compiler-A'), **changes)


class Loader:
    def __init__(self, result=None, *, release_error=False):
        self.result = result
        self.loads = []
        self.releases = []
        self.release_error = release_error

    def load(self, recipe, local_scope):
        self.loads.append((recipe, local_scope))
        return self.result or current(local_scope)

    def release(self, value):
        self.releases.append(value)
        if self.release_error:
            raise RuntimeError('release failed')


class KernelRegistryTest(unittest.TestCase):
    def test_all_rank_specialized_functions_resolve_without_archive(self):
        result = []
        for rank in range(4):
            registry = KernelRegistry(scope(rank))
            loader = Loader()
            loaded = registry.load(requirement(), loader)
            resolved = registry.resolve(requirement())
            self.assertEqual(resolved.scope.rank, rank)
            self.assertIs(resolved, loaded)
            result.append(resolved.variant.binary_sha256)
            self.assertEqual(registry.variants_for([requirement()]), {'embedding': variants()[rank]})
            registry.close()
            self.assertEqual(loader.releases, [resolved])
        self.assertEqual(len(set(result)), 4)

    def test_rejects_same_symbol_wrong_binary_abi_or_compiler(self):
        for changes in (
            {'variant': variants()[0]},
            {'variant': replace(variants()[1], abi_sha256='b' * 64)},
            {'variant': replace(variants()[1], symbol='other')},
            {'compiler_identity': 'compiler-B'},
        ):
            with self.subTest(changes=changes):
                registry = KernelRegistry(scope())
                registry.register(current(**changes))
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    registry.resolve(requirement())
                registry.close()

    def test_rejects_stale_epoch_rank_group_device_context_and_build(self):
        for changes in ({'generation': 'epoch-2'}, {'rank': 0}, {'group': 'other'},
                        {'device': 0}, {'context': 'context-old'}, {'compatibility': 'build-B'}):
            with self.subTest(changes=changes):
                registry = KernelRegistry(scope())
                with self.assertRaisesRegex(ValueError, 'scope'):
                    registry.register(current(replace(scope(), **changes)))
                with self.assertRaisesRegex(ValueError, 'scope'):
                    registry.require_live(replace(scope(), **changes))

    def test_attributes_are_explicit_supported_and_exact(self):
        attrs = (('cluster_x', 2),)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            KernelRegistry(scope()).register(current(attributes=attrs))
        registry = KernelRegistry(scope(), supported_attributes=('cluster_x',))
        registry.register(current(attributes=attrs))
        self.assertEqual(registry.resolve(requirement(attributes=attrs)).attributes, attrs)
        for bad in ((), (('cluster_x', 1),), (('unknown', 2),)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                registry.resolve(requirement(attributes=bad))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            requirement(attributes=(('cluster_x', 2), ('cluster_x', 2)))
        with self.assertRaisesRegex(ValueError, 'invalid'):
            requirement(attributes=(('cluster_x', True),))

    def test_requirement_copies_mutable_lists(self):
        values, attrs = list(variants()), [['cluster_x', 2]]
        recipe = KernelRequirement('embedding', values, attrs, 'compiler-A')
        before = recipe.identity
        values.clear()
        attrs[0][1] = 4
        self.assertEqual(recipe.identity, before)
        self.assertEqual(recipe.attributes, (('cluster_x', 2),))

    def test_bad_world_and_missing_keys_are_rejected(self):
        registry = KernelRegistry(scope())
        with self.assertRaisesRegex(ValueError, 'missing'):
            registry.resolve(requirement())
        registry.register(current())
        with self.assertRaisesRegex(ValueError, 'world size'):
            registry.resolve(requirement(variants=variants()[:2]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            registry.register(current())
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            registry.variants_for([requirement(), requirement()])

    def test_provider_bad_result_is_rolled_back_and_not_registered(self):
        loader = Loader(current(variant=variants()[0]))
        registry = KernelRegistry(scope())
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            registry.load(requirement(), loader)
        self.assertEqual(loader.releases, [loader.result])
        with self.assertRaisesRegex(ValueError, 'missing'):
            registry.resolve(requirement())
        registry.close()
        self.assertEqual(len(loader.releases), 1)

    def test_rollback_failure_preserves_both_errors(self):
        registry = KernelRegistry(scope())
        loader = Loader(current(variant=variants()[0]), release_error=True)
        with self.assertRaises(ExceptionGroup) as errors:
            registry.load(requirement(), loader)
        self.assertEqual(len(errors.exception.exceptions), 2)
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.resolve(requirement())
        loader.release_error = False
        registry.close()
        registry.close()
        self.assertEqual(loader.releases, [loader.result, loader.result])

    def test_shared_owner_released_once_and_close_is_final(self):
        released = []
        registry = KernelRegistry(scope(), release=released.append)
        first = current()
        registry.register(first)
        registry.register(replace(first, key='all-gather', function=124))
        registry.close()
        registry.close()
        self.assertEqual(released, [first])
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.resolve(requirement())
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.register(current())
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.variants_for([])

    def test_owner_is_retained_until_close(self):
        class ModuleLease:
            pass
        owner = ModuleLease()
        weak_owner = weakref.ref(owner)
        record = current(owner=owner)
        registry = KernelRegistry(scope())
        registry.register(record)
        del record, owner
        gc.collect()
        self.assertIsNotNone(weak_owner())
        registry.close()
        gc.collect()
        self.assertIsNone(weak_owner())

    def test_close_attempts_all_owners_even_if_release_fails(self):
        released = []
        def fail(value):
            released.append(value.key)
            raise RuntimeError('release failed')
        registry = KernelRegistry(scope(), release=fail)
        registry.register(current())
        registry.register(current(key='other'))
        with self.assertRaises(ExceptionGroup) as errors:
            registry.close()
        self.assertEqual(released, ['other', 'embedding'])
        self.assertEqual(len(errors.exception.exceptions), 2)
        with self.assertRaises(ExceptionGroup):
            registry.close()
        self.assertEqual(released, ['other', 'embedding', 'other', 'embedding'])

    def test_close_retries_only_failed_lease_and_keeps_owner_alive(self):
        class ModuleLease:
            pass
        calls = []
        def release(value):
            calls.append(value.key)
            if value.key == 'embedding' and calls.count('embedding') == 1:
                raise RuntimeError('transient unload failure')
        registry = KernelRegistry(scope(), release=release)
        owner = ModuleLease()
        weak_owner = weakref.ref(owner)
        registry.register(current(owner=owner))
        registry.register(current(key='other'))
        del owner
        with self.assertRaises(ExceptionGroup):
            registry.close()
        gc.collect()
        self.assertIsNotNone(weak_owner())
        self.assertEqual(calls, ['other', 'embedding'])
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.require_live(scope())
        registry.close()
        gc.collect()
        self.assertIsNone(weak_owner())
        registry.close()
        self.assertEqual(calls, ['other', 'embedding', 'embedding'])

    def test_failed_load_rollback_keeps_new_and_existing_leases_for_close(self):
        existing_releases = []
        registry = KernelRegistry(scope(), release=lambda value: existing_releases.append(value.key))
        registry.register(current(key='existing'))
        bad_loader = Loader(current(variant=variants()[0]), release_error=True)
        with self.assertRaises(ExceptionGroup):
            registry.load(requirement(), bad_loader)
        self.assertEqual(existing_releases, [])
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.resolve(requirement(key='existing'))
        bad_loader.release_error = False
        registry.close()
        registry.close()
        self.assertEqual(existing_releases, ['existing'])
        self.assertEqual(len(bad_loader.releases), 2)

    def test_cancelled_load_rollback_keeps_ownership_for_retry(self):
        class CancelledLoader(Loader):
            def release(self, value):
                self.releases.append(value)
                if len(self.releases) == 1:
                    raise KeyboardInterrupt('cancelled during module release')
        registry = KernelRegistry(scope())
        loader = CancelledLoader(current(variant=variants()[0]))
        with self.assertRaises(BaseExceptionGroup) as errors:
            registry.load(requirement(), loader)
        self.assertIsInstance(errors.exception.exceptions[0], ValueError)
        self.assertIsInstance(errors.exception.exceptions[1], KeyboardInterrupt)
        with self.assertRaisesRegex(ValueError, 'closed'):
            registry.require_live(scope())
        registry.close()
        registry.close()
        self.assertEqual(len(loader.releases), 2)

    def test_cancelled_close_attempts_other_owners_and_retries_only_failed(self):
        calls = []
        def release(value):
            calls.append(value.key)
            if value.key == 'other' and calls.count('other') == 1:
                raise KeyboardInterrupt('cancelled during module release')
        registry = KernelRegistry(scope(), release=release)
        registry.register(current())
        registry.register(current(key='other'))
        with self.assertRaises(BaseExceptionGroup) as errors:
            registry.close()
        self.assertIsInstance(errors.exception.exceptions[0], KeyboardInterrupt)
        self.assertEqual(calls, ['other', 'embedding'])
        registry.close()
        registry.close()
        self.assertEqual(calls, ['other', 'embedding', 'other'])

    def test_existing_kernel_spec_bridge_checks_typed_abi(self):
        argument = Argument(8, (Field(0, 8, 'resource', 'input', extent=16),))
        skeleton = KernelSpec('embedding', (argument,), ())
        spec = replace(skeleton, variants=variants(skeleton.abi_sha256))
        registry = KernelRegistry(scope())
        registry.register(current(variant=spec.variants[1]))
        resolved = registry.resolve_spec(spec, compiler_identity='compiler-A')
        self.assertEqual(resolved.variant.abi_sha256, spec.abi_sha256)
        bad = replace(spec, variants=variants())
        with self.assertRaisesRegex(ValueError, 'ABI'):
            registry.resolve_spec(bad, compiler_identity='compiler-A')

    def test_missing_or_malformed_identity_and_local_function_rejected(self):
        for value in (None, False, 0, -1, 1.5, 'saved-function', b'old-handle', {'old': 123}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                current(function=value)
        with self.assertRaises(ValueError):
            current(owner=None)
        with self.assertRaises(ValueError):
            requirement(compiler_identity='')
        with self.assertRaises(ValueError):
            requirement(variants=(KernelVariant('bad', 'same-symbol', 'a' * 64),))
        with self.assertRaisesRegex(ValueError, 'ABI'):
            requirement(variants=(variants()[0], replace(variants()[1], abi_sha256='b' * 64)))


if __name__ == '__main__':
    unittest.main()
