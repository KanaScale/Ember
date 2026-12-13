"""Submit the validated dense checkpoint views without per-chunk Python handoffs."""
import ctypes as ct
import time

import torch


class Shard(ct.Structure):
    _fields_ = [('src', ct.c_void_p), ('dst', ct.c_void_p), ('rows', ct.c_size_t),
                ('width', ct.c_size_t), ('pitch', ct.c_size_t), ('padding', ct.c_size_t)]


class FileSpan(ct.Structure):
    _fields_ = [('fd', ct.c_int), ('offset', ct.c_size_t)]


class Stats(ct.Structure):
    _fields_ = [('bytes', ct.c_size_t), ('chunks', ct.c_size_t), ('fill', ct.c_double),
                ('wait', ct.c_double), ('submit', ct.c_double)]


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


def transfer(library, pipeline, shards):
    # The list retains the original file mappings until the native stream drains.
    started = time.perf_counter()
    first, second = pipeline.slots
    capacity = first.nbytes
    gates = None
    lib = ct.CDLL(library)
    group = pipeline.replica_group
    spans = None
    if hasattr(shards, 'bind'):
        direct = (group.overlap and hasattr(lib, 'ember_dp_transfer_files') if group is not None
                  else pipeline.read_files and hasattr(lib, 'ember_transfer_files'))
        pipeline.metrics['file_reads'] = direct
        if direct:
            entries, gates, spans = shards.bind_files(capacity)
        else:
            entries, gates = shards.bind(capacity)
        pipeline.metrics['indexed'] = True
    else:
        entries = (Shard * len(shards))()
        for i, (name, rows, source, pad) in enumerate(shards):
            entries[i] = describe(source, pipeline.parameters[name][rows], pad, capacity)
    stats = Stats()
    types = [ct.POINTER(Shard), ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t,
             ct.c_int, ct.c_void_p, ct.POINTER(Stats)]
    args = [entries, len(entries), first.data_ptr(), second.data_ptr(), capacity,
            torch.get_num_threads(), torch.cuda.current_stream().cuda_stream, ct.byref(stats)]
    pipeline.metrics['native_descriptors'] = len(entries)
    pipeline.metrics['native_bind_seconds'] = time.perf_counter() - started
    if pipeline.replica_group is not None:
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
        if error == -2:
            raise OSError('short or failed indexed weight read')
    else:
        submit = lib.ember_transfer if gates is None else lib.ember_transfer_pairs
        if gates is not None:
            args.append(gates)
            types.append(ct.POINTER(ct.c_void_p))
        submit.argtypes, submit.restype = types, ct.c_int
        error = submit(*args)
    if error:
        raise RuntimeError(f'native weight transfer failed with CUDA error {error}')
    pipeline.metrics.update(bytes=stats.bytes, chunks=stats.chunks, host_prepare_seconds=stats.fill,
                            copy_wait_seconds=stats.wait, copy_submit_seconds=stats.submit)
