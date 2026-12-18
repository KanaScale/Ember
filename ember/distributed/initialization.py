"""Early CUDA context retention and ordered backend initialization."""
import os
import time
from datetime import timedelta


def start_primary(rank):
    import ctypes
    from threading import Thread
    state = {}
    def initialize_driver():
        state['started'] = time.perf_counter()
        try:
            driver = ctypes.CDLL('libcuda.so.1')
            driver.cuInit.argtypes = (ctypes.c_uint,)
            driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
            driver.cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
            driver.cuDevicePrimaryCtxRelease.argtypes = (ctypes.c_int,)
            device = ctypes.c_int()
            context = ctypes.c_void_p()
            code = driver.cuInit(0)
            if code:
                raise RuntimeError(f'early CUDA driver initialization failed: {code}')
            code = driver.cuDeviceGet(ctypes.byref(device), rank)
            if code:
                raise RuntimeError(f'early CUDA driver device lookup failed: {code}')
            code = driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), device.value)
            if code:
                raise RuntimeError(f'early CUDA primary context failed: {code}')
            state['driver'], state['device'] = driver, device.value
        except BaseException as error:
            state['error'] = error
        finally:
            state['finished'] = time.perf_counter()
    thread = Thread(target=initialize_driver, name='ember-cuda-driver-init')
    thread.start()
    return thread, state


def _prepare_triton_key():
    started = time.perf_counter()
    from triton.runtime.cache import triton_key
    triton_key()
    return time.perf_counter() - started


def _prepare_backend_imports(rank):
    # Only import modules here. Foundry allocations, symmetric mappings and
    # actual MNNVL workspace binding must remain on the original worker thread.
    import torch
    start = time.perf_counter()
    torch.cuda.set_device(rank)
    import flashinfer.comm
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    return time.perf_counter() - start


def bind_device(rank, config, early_cuda, resident, startup, rendezvous,
                rank_archive, snapshot, stages, started):
    import torch
    import torch.distributed as dist
    from ember.graphs.persistence import prepare_foundry

    if early_cuda is not None:
        thread, state = early_cuda
        if startup.read_files and thread.is_alive() and os.environ.get('EMBER_EARLY_WEIGHT_GC', '1') != '0':
            # Reclaim import cycles while the CUDA context is still in flight.
            # Keep automatic GC enabled throughout binding and serving.
            import gc
            if gc.isenabled():
                begin = time.perf_counter()
                gc.collect(2)
                stages['weight_gc'] = time.perf_counter() - begin
        waiting = time.perf_counter()
        thread.join()
        stages['early_cuda_wait'] = time.perf_counter() - waiting
        if state.get('error') is not None:
            raise state['error']
        stages['early_cuda_init'] = 0.0 if resident else state['finished'] - state['started']
        stages['primary_started_monotonic'] = state['started']
        stages['primary_ready_monotonic'] = state['finished']
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    stages['device_monotonic'] = time.perf_counter()
    stages['device_ready'] = stages['device_monotonic'] - started
    if not resident:
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                                world_size=config.world_size, timeout=timedelta(seconds=config.timeout))
    group = dist.group.WORLD
    stages['process_group_ready'] = time.perf_counter() - started
    if config.uses_init_plan:
        from ember.graphs.restore_init import configure_runtime
        configure_runtime()
    stages["runtime"] = prepare_foundry(config.mode, rank_archive, config.base_addr, config.region_size,
                                        snapshot=snapshot)
    stages['foundry_ready'] = time.perf_counter() - started
    return group
