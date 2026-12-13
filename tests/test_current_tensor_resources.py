import unittest
from unittest.mock import patch

from ember.bindings.binding_identity import BindingScope
from ember.bindings.current_tensor_resources import CurrentTensorResources, TensorSource, _ExternalProvider
from ember.bindings.gemm_calls import TensorView


def scope(generation='g1'):
    return BindingScope(1, 4, 'tp4', generation, 1, 'ctx-1', 'qwen3-bf16')


class FakeStorage:
    def __init__(self, base=4096, nbytes=64, token=1):
        self.base = base
        self.size = nbytes
        self._cdata = token

    def data_ptr(self):
        return self.base

    def nbytes(self):
        return self.size


class FakeTensor:
    def __init__(self, storage, *, offset=0, shape=(8,), stride=(1,), dtype='torch.bfloat16', device='cuda:1'):
        self.storage = storage
        self.offset = offset
        self.shape = shape
        self.steps = stride
        self.dtype = dtype
        self.device = device

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return self.storage.base + self.offset * self.element_size()

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int32': 4,
                'torch.int64': 8, 'torch.uint8': 1}.get(self.dtype, 2)

    def stride(self):
        return self.steps


class CurrentTensorResourcesTests(unittest.TestCase):
    def test_fused_kv_has_one_lease_and_two_explicit_views(self):
        storage = FakeStorage()
        model = {'k': FakeTensor(storage), 'v': FakeTensor(storage, offset=16)}
        resources = CurrentTensorResources(scope(), [
            TensorSource('kv_storage', lambda: model['k']),
            TensorSource('k', lambda: model['k'], alias_of='kv_storage'),
            TensorSource('v', lambda: model['v'], alias_of='kv_storage'),
        ])
        self.assertEqual(resources.catalog.names, ('kv_storage', 'k', 'v'))
        self.assertEqual(resources.catalog.resource('v').root, 'kv_storage')
        self.assertEqual(resources.resolve(resources.view('k', scope()), scope()), 4096)
        self.assertEqual(resources.resolve(resources.view('v', scope()), scope()), 4128)
        with self.assertRaisesRegex(ValueError, 'declared current tensor'):
            resources.resolve(TensorView('kv_storage', 32, (8,), (1,)), scope())
        with self.assertRaisesRegex(ValueError, 'declared current tensor'):
            resources.catalog.resolve(TensorView('kv_storage', 32, (8,), (1,)))
        self.assertEqual(len(resources.catalog._leases), 1)
        lease = resources.catalog._leases[0][0].owner
        resources.close()
        self.assertIsNone(lease.tensor)
        self.assertIs(model['k'].storage, storage)

    def test_accessor_detects_tensor_replacement_and_generation(self):
        model = {'weight': FakeTensor(FakeStorage())}
        resources = CurrentTensorResources(scope(), [TensorSource('weight', lambda: model['weight'])])
        with self.assertRaisesRegex(ValueError, 'scope'):
            resources.require_current(scope('g2'))
        model['weight'] = FakeTensor(FakeStorage(base=8192, token=2))
        with self.assertRaisesRegex(ValueError, 'changed'):
            resources.resolve(TensorView('weight', 0, (8,), (1,)), scope())
        resources.close()

    def test_bare_catalog_rechecks_before_pipeline_access(self):
        model = {'weight': FakeTensor(FakeStorage())}
        resources = CurrentTensorResources(scope(), [TensorSource('weight', lambda: model['weight'])])
        catalog = resources.catalog
        view = TensorView('weight', 0, (8,), (1,))
        self.assertEqual(catalog.resolve(view), 4096)
        self.assertEqual(catalog.resource('weight').address, 4096)
        model['weight'] = FakeTensor(FakeStorage(base=8192, token=2))
        for access in (lambda: catalog.require_live(scope()),
                       lambda: catalog.resource('weight'),
                       lambda: catalog.resolve(view)):
            with self.subTest(access=access):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    access()
        resources.close()
        with self.assertRaisesRegex(ValueError, 'not live'):
            catalog.require_live(scope())

    def test_in_place_storage_swap_and_view_change_fail(self):
        tensor = FakeTensor(FakeStorage())
        resources = CurrentTensorResources(scope(), [TensorSource('weight', lambda: tensor)])
        tensor.storage = FakeStorage(base=8192, token=2)
        with self.assertRaisesRegex(ValueError, 'changed'):
            resources.require_current(scope())
        resources.close()
        tensor = FakeTensor(FakeStorage())
        resources = CurrentTensorResources(scope(), [TensorSource('weight', lambda: tensor)])
        tensor.steps = (2,)
        with self.assertRaisesRegex(ValueError, 'changed'):
            resources.require_current(scope())
        resources.close()

    def test_bad_extent_pointer_device_and_dtype_fail_closed(self):
        cases = [
            FakeTensor(FakeStorage(nbytes=16), offset=8, shape=(8,)),
            FakeTensor(FakeStorage(), device='cuda:0'),
            FakeTensor(FakeStorage(), dtype='torch.float16'),
            FakeTensor(FakeStorage(), stride=(0,)),
        ]
        for tensor in cases:
            with self.subTest(tensor=tensor):
                with self.assertRaises(ValueError):
                    CurrentTensorResources(scope(), [TensorSource('bad', lambda t=tensor: t)])
        tensor = FakeTensor(FakeStorage())
        tensor.data_ptr = lambda: 9999
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            CurrentTensorResources(scope(), [TensorSource('bad', lambda: tensor)])
        del tensor.storage._cdata
        with self.assertRaisesRegex(ValueError, 'unsupported tensor/storage API'):
            CurrentTensorResources(scope(), [TensorSource('bad', lambda: tensor)])

    def test_explicit_alias_and_undeclared_overlap(self):
        storage = FakeStorage()
        k = FakeTensor(storage)
        v = FakeTensor(storage, offset=16)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            CurrentTensorResources(scope(), [TensorSource('k', lambda: k), TensorSource('v', lambda: v)])
        with self.assertRaisesRegex(ValueError, 'share root'):
            CurrentTensorResources(scope(), [TensorSource('k', lambda: k),
                TensorSource('v', lambda: FakeTensor(FakeStorage(base=8192, token=2)), alias_of='k')])

    def test_catalog_rollback_releases_external_lease(self):
        storage = FakeStorage()
        k = FakeTensor(storage)
        v = FakeTensor(storage, offset=16)
        released = []
        original = _ExternalProvider.release

        def record(provider, allocation):
            released.append(allocation.owner)
            original(provider, allocation)

        with patch.object(_ExternalProvider, 'release', record):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                CurrentTensorResources(scope(), [TensorSource('k', lambda: k), TensorSource('v', lambda: v)])
        self.assertEqual(len(released), 2)
        self.assertTrue(all(lease.tensor is None for lease in released))

    def test_cpu_device_must_be_explicit(self):
        tensor = FakeTensor(FakeStorage(), device='cpu')
        with self.assertRaisesRegex(ValueError, 'device mismatch'):
            CurrentTensorResources(scope(), [TensorSource('x', lambda: tensor)])
        resources = CurrentTensorResources(scope(), [TensorSource('x', lambda: tensor)], device='cpu')
        self.assertEqual(resources.resolve(resources.view('x', scope()), scope()), 4096)
        resources.close()


if __name__ == '__main__':
    unittest.main()
