import hashlib
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.cuda_module_provider import CudaModuleProvider
from ember.research.graph_template import KernelVariant
from ember.research.kernel_registry import KernelRegistry, KernelRequirement


class Driver:
    def __init__(self, context, device):
        self.context = context
        self.device = device
        self.loaded = []
        self.unloaded = []
        self.missing = False
        self.fail_unload = False

    def current_context(self):
        return self.context

    def current_device(self):
        return self.device

    def load_module(self, binary):
        self.loaded.append(binary)
        return len(self.loaded) + 0x1000 + (self.device << 16)

    def get_function(self, module, symbol):
        if self.missing:
            raise ValueError('missing symbol')
        return module + 0x100

    def unload_module(self, module):
        if self.fail_unload:
            raise RuntimeError('unload failed')
        self.unloaded.append(module)


class CudaModuleProviderTests(unittest.TestCase):
    def test_each_rank_loads_its_current_binary_and_owner(self):
        binaries = tuple(f'current-compiled-{rank}'.encode() for rank in range(4))
        variants = tuple(KernelVariant(hashlib.sha256(blob).hexdigest(),
                         'current_kernel', 'a' * 64) for blob in binaries)
        req = KernelRequirement('probe', variants, (), 'compiler-A')
        functions = []
        for rank in range(4):
            scope = BindingScope(rank, 4, 'tp4', 'generation-1', rank,
                                 f'cucontext:{0x2000 + rank:x}', 'qwen3-bf16')
            driver = Driver(0x2000 + rank, rank)
            source = lambda _req, _scope, blob=binaries[rank]: blob
            provider = CudaModuleProvider(driver, source, context=driver.context)
            registry = KernelRegistry(scope)
            loaded = registry.load(req, provider)
            loaded.owner.require_live(scope)
            self.assertEqual(driver.loaded, [binaries[rank]])
            self.assertEqual(loaded.owner.binary_identity.sha256,
                             variants[rank].binary_sha256)
            functions.append(loaded.function)
            registry.close()
            self.assertEqual(driver.unloaded, [0x1001 + (rank << 16)])
            with self.assertRaisesRegex(ValueError, 'expired'):
                loaded.owner.require_live(scope)
        self.assertEqual(len(set(functions)), 4)

    def test_wrong_current_bytes_rejected_before_module_load(self):
        blob = b'expected'
        req = KernelRequirement('probe', (KernelVariant(
            hashlib.sha256(blob).hexdigest(), 'kernel', 'a' * 64),),
            (), 'compiler-A')
        scope = BindingScope(0, 1, 'tp', 'g1', 0, 'cucontext:2000', 'build')
        driver = Driver(0x2000, 0)
        registry = KernelRegistry(scope)
        provider = CudaModuleProvider(driver, lambda *_: b'wrong', context=0x2000)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            registry.load(req, provider)
        self.assertEqual(driver.loaded, [])
        registry.close()

    def test_missing_symbol_rolls_back_and_context_change_blocks_use(self):
        blob = b'current'
        req = KernelRequirement('probe', (KernelVariant(
            hashlib.sha256(blob).hexdigest(), 'kernel', 'a' * 64),),
            (), 'compiler-A')
        scope = BindingScope(0, 1, 'tp', 'g1', 0, 'cucontext:2000', 'build')
        driver = Driver(0x2000, 0)
        provider = CudaModuleProvider(driver, lambda *_: blob, context=0x2000)
        registry = KernelRegistry(scope)
        driver.missing = True
        with self.assertRaisesRegex(ValueError, 'missing symbol'):
            registry.load(req, provider)
        self.assertEqual(driver.unloaded, [0x1001])
        driver.missing = False
        current = registry.load(req, provider)
        driver.context = 0x3000
        with self.assertRaisesRegex(ValueError, 'expired'):
            current.owner.require_live(scope)
        with self.assertRaises(BaseExceptionGroup):
            registry.close()
        driver.context = 0x2000
        registry.close()
        self.assertEqual(driver.unloaded, [0x1001, 0x1002])

    def test_failed_rollback_keeps_module_owner_for_retry(self):
        blob = b'current'
        req = KernelRequirement('probe', (KernelVariant(
            hashlib.sha256(blob).hexdigest(), 'kernel', 'a' * 64),),
            (), 'compiler-A')
        scope = BindingScope(0, 1, 'tp', 'g1', 0, 'cucontext:2000', 'build')
        driver = Driver(0x2000, 0)
        driver.missing = True
        driver.fail_unload = True
        provider = CudaModuleProvider(driver, lambda *_: blob, context=0x2000)
        registry = KernelRegistry(scope)
        with self.assertRaises(BaseExceptionGroup):
            registry.load(req, provider)
        with self.assertRaisesRegex(ValueError, 'rollback pending'):
            registry.load(req, provider)
        driver.fail_unload = False
        provider.retry_rollback()
        self.assertEqual(driver.unloaded, [0x1001])
        registry.close()


if __name__ == '__main__':
    unittest.main()
