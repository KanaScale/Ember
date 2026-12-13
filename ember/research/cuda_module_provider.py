"""Current rank CUDA module loader for the fixed v2 kernel registry.

The binary comes from a current compiler/provider, never a target-rank graph
archive. This registers CUDA Driver handles with KernelRegistry; Foundry's
strict current-function registrar is a separate native integration step.
"""
from __future__ import annotations

import ctypes
import sys

from ember.bindings.binding_identity import BindingScope
from ember.bindings.foundry_binary_identity import identify_current_binary
from .kernel_registry import CurrentKernel, KernelRequirement


class CudaDriver:
    """Minimal CUDA Driver API calls, loaded only on explicit construction."""

    def __init__(self, library=None):
        self.library = library or (
            ctypes.WinDLL('nvcuda.dll') if sys.platform == 'win32'
            else ctypes.CDLL('libcuda.so.1'))
        signatures = (
            ('cuCtxGetCurrent', [ctypes.POINTER(ctypes.c_void_p)]),
            ('cuCtxGetDevice', [ctypes.POINTER(ctypes.c_int)]),
            ('cuModuleLoadDataEx', [ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.c_void_p, ctypes.c_uint,
                                    ctypes.c_void_p, ctypes.c_void_p]),
            ('cuModuleGetFunction', [ctypes.POINTER(ctypes.c_void_p),
                                     ctypes.c_void_p, ctypes.c_char_p]),
            ('cuModuleUnload', [ctypes.c_void_p]),
        )
        for name, args in signatures:
            fn = getattr(self.library, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int

    @staticmethod
    def _ok(result, operation):
        if result != 0:
            raise RuntimeError(f'{operation} failed with CUDA error {result}')

    def current_context(self):
        context = ctypes.c_void_p()
        self._ok(self.library.cuCtxGetCurrent(ctypes.byref(context)),
                 'cuCtxGetCurrent')
        if not context.value:
            raise ValueError('no current CUDA context')
        return context.value

    def current_device(self):
        device = ctypes.c_int()
        self._ok(self.library.cuCtxGetDevice(ctypes.byref(device)),
                 'cuCtxGetDevice')
        return device.value

    def load_module(self, binary: bytes):
        image = ctypes.create_string_buffer(binary + b'\0')
        module = ctypes.c_void_p()
        self._ok(self.library.cuModuleLoadDataEx(
            ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p),
            0, None, None), 'cuModuleLoadDataEx')
        if not module.value:
            raise ValueError('CUDA returned a null module')
        return module.value

    def get_function(self, module: int, symbol: str):
        function = ctypes.c_void_p()
        self._ok(self.library.cuModuleGetFunction(
            ctypes.byref(function), ctypes.c_void_p(module),
            symbol.encode('utf-8')), 'cuModuleGetFunction')
        if not function.value:
            raise ValueError('CUDA returned a null function')
        return function.value

    def unload_module(self, module: int):
        self._ok(self.library.cuModuleUnload(ctypes.c_void_p(module)),
                 'cuModuleUnload')


class CurrentCudaModuleOwner:
    """A module lease that checks the same current context before use/close."""

    def __init__(self, scope, driver, module, context, binary_identity):
        self.scope = scope
        self.driver = driver
        self.module = module
        self.context = context
        self.binary_identity = binary_identity
        self.library_kernel = False
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live or self.driver.current_context() != self.context:
            raise ValueError('current CUDA module/context lease expired')
        if self.driver.current_device() != self.scope.device:
            raise ValueError('current CUDA module device changed')

    def close(self):
        if not self.live:
            return
        self.require_live(self.scope)
        self.driver.unload_module(self.module)
        self.live = False


class CudaModuleProvider:
    """KernelRegistry.load provider for one current rank and CUDA context.

    ``binary_source`` returns the current compiled image for a requirement.
    The provider does not compile it, infer an ABI, or register it in Foundry.
    Registry close is allowed only after graph/stream drain.
    """

    def __init__(self, driver, binary_source, *, context: int):
        if not callable(binary_source) or type(context) is not int or context <= 0:
            raise ValueError('current CUDA binary source/context required')
        self.driver = driver
        self.binary_source = binary_source
        self.context = context
        self._pending_rollback = []

    def _current(self, scope):
        if (not isinstance(scope, BindingScope)
                or scope.context != f'cucontext:{self.context:x}'
                or self.driver.current_context() != self.context
                or self.driver.current_device() != scope.device):
            raise ValueError('current CUDA context/device differs from scope')

    def load(self, requirement, scope):
        if self._pending_rollback:
            raise ValueError('CUDA module rollback pending; provider cannot load')
        if not isinstance(requirement, KernelRequirement):
            raise ValueError('current kernel requirement required')
        requirement.validate()
        scope.validate()
        self._current(scope)
        if len(requirement.variants) != scope.world_size:
            raise ValueError('current kernel world size mismatch')
        variant = requirement.variants[scope.rank]
        if '\0' in variant.symbol:
            raise ValueError('NUL in CUDA function symbol')
        binary = self.binary_source(requirement, scope)
        if not isinstance(binary, bytes):
            raise ValueError('current compiler must return binary bytes')
        identity = identify_current_binary(binary,
            expected_sha256=variant.binary_sha256)
        module = self.driver.load_module(binary)
        owner = CurrentCudaModuleOwner(scope, self.driver, module,
                                       self.context, identity)
        try:
            self._current(scope)
            function = self.driver.get_function(module, variant.symbol)
            owner.require_live(scope)
            return CurrentKernel(requirement.key, scope, variant, function,
                                 owner, requirement.attributes,
                                 requirement.compiler_identity)
        except BaseException as error:
            try:
                owner.close()
            except BaseException as cleanup:
                self._pending_rollback.append(owner)
                raise BaseExceptionGroup('CUDA function load and rollback failed',
                                         [error, cleanup]) from None
            raise

    def release(self, current):
        if not isinstance(current, CurrentKernel) or not isinstance(
                current.owner, CurrentCudaModuleOwner):
            raise ValueError('current CUDA module owner required')
        current.owner.close()

    def retry_rollback(self):
        """Retry failed load cleanup after restoring the original context."""
        errors = []
        for owner in tuple(self._pending_rollback):
            try:
                owner.close()
            except BaseException as error:
                errors.append(error)
            else:
                self._pending_rollback.remove(owner)
        if errors:
            raise BaseExceptionGroup('CUDA module rollback still pending', errors)
