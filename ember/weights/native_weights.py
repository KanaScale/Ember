"""Submit the validated dense checkpoint views without per-chunk Python handoffs."""
import ctypes as ct
import gc
import os
import time


class Shard(ct.Structure):
    _fields_ = [('src', ct.c_void_p), ('dst', ct.c_void_p), ('rows', ct.c_size_t),
                ('width', ct.c_size_t), ('pitch', ct.c_size_t), ('padding', ct.c_size_t)]


class FileSpan(ct.Structure):
    _fields_ = [('fd', ct.c_int), ('offset', ct.c_size_t)]


class Stats(ct.Structure):
    _fields_ = [('bytes', ct.c_size_t), ('chunks', ct.c_size_t), ('fill', ct.c_double),
                ('wait', ct.c_double), ('submit', ct.c_double)]


def transfer_options(lib):
    query = getattr(lib, 'ember_weight_options', None)
    flags = query() if query else 0
    if not query and any(os.environ.get(k) == '1' for k in
                         ('EMBER_WEIGHT_WC', 'EMBER_WEIGHT_ASYNC_SUBMIT')):
        raise RuntimeError('weight transfer options require a rebuilt transfer library')
    return dict(write_combined=bool(flags & 1), async_submit=bool(flags & 2))


def write_combined_slots(library):
    """Keep the CUDA allocation alive for every view of the host tensor."""
    import weakref
    import torch
    from ember.resources.resource_runtime import Allocation, TensorSlotProvider

    lib = ct.CDLL(library)
    allocate = lib.ember_weight_host_alloc
    allocate.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
    free = lib.cudaFreeHost
    free.argtypes = [ct.c_void_p]

    class Slots(TensorSlotProvider):
        def allocate(self, spec, scope):
            ptr = ct.c_void_p()
            rc = allocate(ct.byref(ptr), spec.nbytes)
            if rc:
                raise RuntimeError(f'cudaHostAlloc failed: {rc}')
            buffer = (ct.c_ubyte * spec.nbytes).from_address(ptr.value)
            weakref.finalize(buffer, free, ptr)
            owner = torch.frombuffer(buffer, dtype=getattr(torch, spec.dtype))
            self.tensors[spec.name] = owner
            return Allocation(ptr.value, spec.nbytes, owner, scope)

    return Slots('cpu', pin_memory=True)


def describe(src, dst, pad, capacity):
    if (src.device.type != 'cpu' or src.dtype != dst.dtype or src.ndim not in (1, 2)
            or src.stride(-1) != 1 or not dst.is_contiguous()
            or src.shape[1:] != dst.shape[1:] or src.size(0) > dst.size(0)
            or (not pad and src.size(0) != dst.size(0))):
        raise ValueError('unsupported native weight view')
    width = src.element_size() * (src.size(1) if src.ndim == 2 else 1)
    if not 0 < width <= capacity:
        raise ValueError('native weight row does not fit a staging slot')
    return Shard(src.data_ptr(), dst.data_ptr(), src.size(0), width,
                 src.stride(0) * src.element_size(), (dst.size(0) - src.size(0)) * width)


def prepare_plan(pipeline):
    """Bind the checkpoint before concurrent model setup can delay each open."""
    shards = pipeline.shards
    if not (pipeline.read_files and pipeline.replica_group is None
            and getattr(shards, 'transfer_sha256', None)
            and os.environ.get('EMBER_WEIGHT_TRANSFER_PLAN', '1') != '0'):
        return
    start = time.perf_counter()
    cpu = time.thread_time()
    collections = gc.get_stats()[2]['collections']
    lib = ct.CDLL(pipeline.native_library)
    if not hasattr(lib, 'ember_transfer_planned'):
        return
    shards.timings['library'] = time.perf_counter() - start
    if pipeline.mapped is not None:
        from .weight_transfer import SLOT_BYTES
        pipeline.mapped.bind(shards)
        capacity = SLOT_BYTES
    else:
        capacity = pipeline.slots[0].nbytes
    bound = shards.bind_plan(capacity, pipeline.parameters, pipeline.weight_layout)
    pipeline.metrics.update(prebind_seconds=time.perf_counter() - start,
                            prebind_cpu_seconds=time.thread_time() - cpu)
    return lib, bound, collections


def transfer(library, pipeline, shards):
    import torch
    # The list retains the original file mappings until the native stream drains.
    started = time.perf_counter()
    cpu = time.thread_time()
    if pipeline.mapped is None:
        first, second = pipeline.slots
        capacity = first.nbytes
    gates = spans = None
    group = pipeline.replica_group
    planned = pipeline.prepared_transfer is not None
    if planned:
        lib, bound, collections = pipeline.prepared_transfer
        entries, count, base, size, table, descriptors = bound
        pipeline.prepared_transfer = None
        timing = shards.timings
        pipeline.metrics.update(indexed=True, transfer_plan=True, file_reads=True, **transfer_options(lib))
    else:
        collections = gc.get_stats()[2]['collections']
        lib = ct.CDLL(library)
        timing = dict(library=time.perf_counter() - started)
        if hasattr(shards, 'bind'):
            direct = (group.overlap and hasattr(lib, 'ember_dp_transfer_files') if group is not None
                      else pipeline.read_files and hasattr(lib, 'ember_transfer_files'))
            if direct:
                entries, gates, spans = shards.bind_files(capacity)
            else:
                entries, gates = shards.bind(capacity)
            timing.update(getattr(shards, 'timings', {}))
            pipeline.metrics.update(indexed=True, transfer_plan=False, file_reads=direct)
        else:
            entries = (Shard * len(shards))()
            for i, (name, rows, source, pad) in enumerate(shards):
                entries[i] = describe(source, pipeline.parameters[name][rows], pad, capacity)
        count = descriptors = len(entries)
    dispatch = time.perf_counter()
    stats = Stats()
    types = [ct.POINTER(Shard), ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t,
             ct.c_int, ct.c_void_p, ct.POINTER(Stats)]
    stream = torch.cuda.current_stream().cuda_stream
    if pipeline.mapped is None:
        args = [entries, count, first.data_ptr(), second.data_ptr(), capacity,
                torch.get_num_threads(), stream, ct.byref(stats)]
    timing['stream'] = time.perf_counter() - dispatch
    wall = time.perf_counter() - started + pipeline.metrics.get('prebind_seconds', 0)
    cpu_used = time.thread_time() - cpu + pipeline.metrics.get('prebind_cpu_seconds', 0)
    pipeline.metrics.update(native_descriptors=descriptors, native_bind_seconds=wall,
                            native_bind_cpu_seconds=cpu_used,
                            bind_full_collections=gc.get_stats()[2]['collections'] - collections,
                            bind_stages=timing)
    if pipeline.mapped is not None:
        pipeline.metrics['planned_fragments'] = count
        pipeline.mapped.submit(lib, base, size, table, stream, stats, pipeline.metrics)
        error = 0
    elif planned:
        pipeline.metrics['planned_fragments'] = count
        tp = pipeline.tp
        types[0] = ct.c_char_p
        types.extend([ct.c_void_p, ct.c_size_t, ct.POINTER(FileSpan), ct.c_size_t])
        args.extend([base, size, table, len(table)])
        if tp is not None:
            submit = lib.ember_transfer_tp
            types.append(ct.POINTER(type(tp)))
            args.append(tp.bind(count))
        else:
            submit = lib.ember_transfer_planned
        submit.argtypes = types
        submit.restype = ct.c_int
        error = submit(*args)
        if tp is not None:
            pipeline.metrics.update(tp.metrics())
        if hasattr(lib, 'ember_planned_clock'):
            marks = (ct.c_double * 3)()
            lib.ember_planned_clock.restype = None
            lib.ember_planned_clock(marks)
            pipeline.metrics.update(read_dispatch_monotonic=marks[0],
                                    first_h2d_monotonic=marks[1], dma_done_monotonic=marks[2])
        if error == -3:
            raise ValueError('invalid packed weight transfer range')
    elif group is not None:
        from .replica_gather import gather_weights
        if gates is not None or not pipeline.metrics.get('indexed'):
            raise ValueError('DP gather requires a dense weight index')
        if spans is not None:
            args.append(spans)
            types.append(ct.POINTER(FileSpan))
        error = gather_weights(lib, pipeline, entries, args, types, file_reads=spans is not None)
    elif spans is not None:
        submit = lib.ember_transfer_files
        submit.argtypes = types + [ct.POINTER(FileSpan), ct.POINTER(FileSpan)]
        submit.restype = ct.c_int
        error = submit(*args, spans, gates)
    else:
        submit = lib.ember_transfer if gates is None else lib.ember_transfer_pairs
        if gates is not None:
            args.append(gates)
            types.append(ct.POINTER(ct.c_void_p))
        submit.argtypes, submit.restype = types, ct.c_int
        error = submit(*args)
    if error == -2:
        raise OSError('short or failed indexed weight read')
    if error:
        raise RuntimeError(f'native weight transfer failed with CUDA error {error}')
    pipeline.metrics.update(bytes=stats.bytes, chunks=stats.chunks, host_prepare_seconds=stats.fill,
                            copy_wait_seconds=stats.wait, copy_submit_seconds=stats.submit)
