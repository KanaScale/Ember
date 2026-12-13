"""Current module images shared only within an exclusive preparation epoch.

The Framework forbids module unload/reload during this context. Each lookup
still comes from a current captured node; this caches image bytes, not CUDA
functions or executable parameters. Captures are retained through the epoch.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar('ember_current_binary_catalog', default=None)


@contextmanager
def current_binary_catalog(scope):
    scope.validate()
    if _active.get() is not None:
        raise ValueError('current binary catalog cannot nest')
    state = dict(scope=scope, images={}, owners={}, lookups=0, copies=0)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)


def copy_current_binary(ops, handle, library_kernel, *, scope, capture):
    state = _active.get()
    if state is None:
        return ops.copy_current_binary_for_handle(handle, library_kernel)
    state['scope'].require_same(scope)
    if (type(handle) is not int or handle <= 0 or type(library_kernel) is not bool
            or int(capture.raw_cuda_graph()) <= 0):
        raise ValueError('current binary catalog requires a live captured source')
    state['lookups'] += 1
    key = (id(ops), handle, library_kernel)
    state['owners'][id(capture)] = capture
    if key not in state['images']:
        crc, binary = ops.copy_current_binary_for_handle(handle, library_kernel)
        if type(crc) is not int or type(binary) is not bytes or not binary:
            raise ValueError('current module image copy failed')
        state['images'][key] = (ops, (crc, binary))
        state['copies'] += 1
    return state['images'][key][1]
