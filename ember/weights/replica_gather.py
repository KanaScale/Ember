"""Startup-only AllGather for identical indexed dense replicas on one node."""
import array
from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass
from datetime import timedelta
import json
import mmap
import os
import socket
import time


@dataclass(frozen=True)
class ReplicaGroup:
    rank: int
    size: int
    store: str
    overlap: bool = True


def supports_nvlink(devices, library):
    """Probe the selected library and links without creating a CUDA context."""
    try:
        import pynvml as nv
        lib = ct.CDLL(library)
        for symbol in ('ember_dp_transfer', 'ember_map_slots', 'ember_unmap_slots'):
            getattr(lib, symbol)
    except (ImportError, OSError, AttributeError):
        return False
    try:
        nv.nvmlInit()
        try:
            handles = [nv.nvmlDeviceGetHandleByIndex(int(d)) if d.isdecimal()
                       else nv.nvmlDeviceGetHandleByUUID(d) for d in devices]
            return all(nv.nvmlDeviceGetP2PStatus(src, dst, nv.NVML_P2P_CAPS_INDEX_NVLINK)
                       == nv.NVML_P2P_STATUS_OK
                       for i, src in enumerate(handles) for j, dst in enumerate(handles) if i != j)
        finally:
            nv.nvmlShutdown()
    except nv.NVMLError:
        return False


def _splittable(rows, width, pitch, padding, size):
    return pitch == width and not padding and rows * width > 0 and rows * width % (2 * size) == 0


def stripe_unit(ops):
    """SAVE: greatest common contiguous length in BF16 elements, zero for sharded views."""
    from math import gcd
    unit = 0
    for _, _, _, _, rows, width, pitch, pad, pair in ops:
        if pair is not None or not _splittable(rows, width, pitch, pad, 1):
            return 0
        unit = gcd(unit, rows * width // 2)
    return unit


def splittable_index(path, size):
    # All replica checksums agree. Workers still verify their own bytes before DMA.
    version, _, _, ops = json.loads(path.read_bytes())
    unit = stripe_unit(ops) if version == 1 else 0
    return bool(unit and unit % size == 0)


def stripe_bytes(entry, size):
    if not _splittable(entry.rows, entry.width, entry.pitch, entry.padding, size):
        raise ValueError('DP AllGather requires contiguous unpadded, equally splittable BF16 views')
    return entry.width * entry.rows // size


def _map(lib, stack, size, fd=-1):
    handle = ct.c_int(fd)
    ptr = ct.c_void_p()
    error = lib.ember_map_slots(ct.byref(handle), ct.c_size_t(size), ct.byref(ptr))
    if error:
        raise RuntimeError(f'DP peer mapping failed with CUDA driver error {error}')
    stack.callback(_unmap, lib, ptr, size)
    return ptr.value, handle.value


def _unmap(lib, ptr, size):
    error = lib.ember_unmap_slots(ptr, ct.c_size_t(size))
    if error:
        raise RuntimeError(f'DP peer unmap failed with CUDA driver error {error}')


def _exchange(lib, group, size, stack):
    """Pass Linux CUDA VMM descriptors over private local sockets, once per LOAD."""
    import torch.distributed as dist
    rank, count = group.rank, group.size
    store = dist.FileStore(group.store, count)
    store.set_timeout(timedelta(seconds=30))
    progress = group.store + '.progress'
    if rank == 0:
        with open(progress, 'xb') as f:
            f.truncate(64 * count)
    paths = [group.store + f'.{i}' for i in range(count)]
    slots = (ct.c_void_p * count)()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.settimeout(30)
        channel.bind(paths[rank])
        slots[rank], fd = _map(lib, stack, size)
        try:
            store.set(str(rank), b'ready')
            store.wait([str(i) for i in range(count)])
            rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))]
            for peer in range(count):
                if peer != rank:
                    channel.sendmsg([bytes([rank])], rights, 0, paths[peer])
        finally:
            os.close(fd)
        for _ in range(count - 1):
            data, descriptors, _, _ = socket.recv_fds(channel, 1, 1)
            incoming, = descriptors
            try:
                peer = data[0]
                if peer >= count or slots[peer]:
                    raise RuntimeError('unexpected weight peer')
                slots[peer], _ = _map(lib, stack, size, incoming)
            finally:
                os.close(incoming)
    with open(progress, 'r+b') as f:
        control = stack.enter_context(mmap.mmap(f.fileno(), 0))
    return slots, control


def gather_weights(lib, pipeline, entries, args, types, *, file_reads):
    group = pipeline.replica_group
    local = sum(stripe_bytes(entry, group.size) for entry in entries)
    start = time.perf_counter()
    with ExitStack() as stack:
        slots, control = _exchange(lib, group, 2 * pipeline.slots[0].nbytes, stack)
        progress = ct.addressof(ct.c_int.from_buffer(control))
        pipeline.metrics['dp_transfer_overlap'] = file_reads
        submit = lib.ember_dp_transfer_files if file_reads else lib.ember_dp_transfer
        submit.argtypes = types + [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_void_p,
                                   ct.POINTER(ct.c_double)]
        submit.restype = ct.c_int
        wait = ct.c_double()
        setup = time.perf_counter() - start
        error = submit(*args, slots, group.rank, group.size, progress, ct.byref(wait))
        end = time.perf_counter()
    if error == -2:
        raise OSError('short or failed DP checkpoint read')
    if error < 0:
        raise RuntimeError('DP weight AllGather timed out or a peer failed')
    pipeline.metrics.update(dp_rank=group.rank, dp_size=group.size,
                            dp_peer_bytes=local * (group.size - 1), dp_setup_seconds=setup,
                            dp_peer_wait_seconds=wait.value, dp_teardown_seconds=time.perf_counter() - end)
    return error
