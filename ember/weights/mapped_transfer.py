"""Direct file-page DMA for the standalone dense weight pipeline.

Compile registration windows from a verified SAVE transfer plan. No weight copy
or device address is persisted. One record is either a window or a copy in it.
"""
import ctypes as ct
from hashlib import sha256
import json
import mmap
from pathlib import Path
import struct

from .weight_transfer import READ, SLOT_BYTES


WINDOW_BYTES = 512 << 20
ENTRY = struct.Struct('<5Q')


def _ranges(records):
    # Undo host-slot cuts. Keep distinct file/row spans and final GPU offsets.
    spans = []
    end = 0
    for dst, n, w, pitch, file, offset, partner, _, _ in records:
        if not w or partner or not n or pitch < w or n % w or dst < end:
            raise ValueError('mapped transfer requires disjoint dense unpaired reads')
        if spans:
            f, o, d, size, width, stride = spans[-1]
            if (file, offset, dst, w, pitch) == (f, o + size//width*stride, end, width, stride):
                spans[-1][3] += n
                end += n
                continue
        spans.append([file, offset, dst, n, w, pitch])
        end = dst + n
    return sorted(spans)


def windows(records, limit=WINDOW_BYTES, page=4096):
    """Allow small file gaps. Split large transfers only on full rows."""
    if limit < page or limit % page:
        raise ValueError('window must contain whole pages')
    ops = []
    for file, offset, dst, size, width, pitch in _ranges(records):
        while size:
            if ops and (file != owner or offset < start or offset > end + (2 << 20) or offset + width > start + limit):
                yield owner, start, end, ops
                ops = []
            if not ops:
                owner = file
                start = end = offset // page * page
            available = start + limit - offset
            if available < width:
                raise ValueError('row too wide for registration window')
            rows = min(size // width, 1 + (available - width) // pitch)
            count = rows * width
            ops.append((dst, count, width, pitch, offset - start))
            stop = offset + (rows - 1) * pitch + width
            end = max(end, (stop + page - 1) // page * page)
            size -= count
            dst += count
            offset += rows * pitch
    if ops:
        yield owner, start, end, ops


def compile_rank(raw, digest, rank, world, limit=WINDOW_BYTES):
    if sha256(raw).hexdigest() != digest:
        raise ValueError('mapped source differs from SAVE')
    header, records = raw.split(b'\n', 1)
    version, owner, width, _, _, slot, _ = json.loads(header)
    if (version, owner, width, slot) != (1, rank, world, SLOT_BYTES):
        raise ValueError('incompatible mapped transfer header')
    page = mmap.PAGESIZE
    data = bytearray()
    for file, start, end, ops in windows(READ.iter_unpack(records), limit, page):
        # Disjoint destinations allow separate CUDA event intervals for 1D/2D.
        ops.sort(key=lambda op: op[2] != op[3])
        flat = sum(w == p for _, _, w, p, _ in ops)
        data += ENTRY.pack(file, start, end - start, flat, len(ops))
        for op in ops:
            data += ENTRY.pack(*op)
    if not data:
        raise ValueError('empty mapped plan')
    meta = json.dumps([1, digest, page, limit, sha256(data).hexdigest()]).encode()
    return meta + b'\n' + data


def compile_archive(archive, directory):
    source = json.loads((archive / 'complete.json').read_bytes())
    hashes = source['execution_plan']['payload']['group']['weight_transfers']
    plans = [compile_rank((archive/f'rank_{i}'/'weight-transfer.bin').read_bytes(), h, i, len(hashes))
             for i, h in enumerate(hashes)]
    directory.mkdir()
    for i, data in enumerate(plans):
        (directory/f'rank_{i}.bin').write_bytes(data)


class MappedStats(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in (
        'windows', 'registered_bytes', 'peak_registered_bytes', 'flat_calls', 'strided_calls',
        'flat_bytes', 'strided_bytes')] + [(k, ct.c_double) for k in (
        'mmap_seconds', 'register_seconds', 'unregister_seconds', 'munmap_seconds',
        'flat_dma_seconds', 'strided_dma_seconds', 'read_dispatch_monotonic',
        'first_h2d_monotonic', 'dma_done_monotonic')]


class MappedTransfer:
    def __init__(self, directory, depth=2):
        if depth not in (1, 2):
            raise ValueError('expected one or two registered windows')
        self.directory = Path(directory)
        self.depth = depth

    def bind(self, reader):
        raw = (self.directory/f'rank_{reader.rank}.bin').read_bytes()
        header, data = raw.split(b'\n', 1)
        version, digest, page, limit, checksum = json.loads(header)
        if ((version, digest, page) != (1, reader.transfer_sha256, mmap.PAGESIZE)
                or not data or len(data) % ENTRY.size or sha256(data).hexdigest() != checksum):
            raise ValueError('mapped plan differs from SAVE or host page size')
        self.limit = limit
        self.data = data

    def submit(self, lib, base, size, table, stream, stats, metrics):
        from .native_weights import FileSpan, Stats
        info = MappedStats()
        ptr, n = ct.c_void_p, ct.c_size_t
        submit = lib.ember_transfer_mapped
        submit.argtypes = [ct.c_char_p, n, ptr, n, ct.POINTER(FileSpan), n, n, ct.c_int,
                           ptr, ct.POINTER(Stats), ct.POINTER(MappedStats)]
        submit.restype = ct.c_int
        rc = submit(self.data, len(self.data)//ENTRY.size, base, size, table, len(table),
                    self.limit, self.depth, stream, ct.byref(stats), ct.byref(info))
        if rc:
            raise RuntimeError(f'file DMA failed at window {info.windows}, status {rc}')
        metrics.update(mapped_transfer=True, mapped_depth=self.depth, mapped_window_bytes=self.limit,
                       **{k:getattr(info, k) for k, _ in info._fields_})


if __name__ == '__main__':
    import sys
    compile_archive(Path(sys.argv[1]), Path(sys.argv[2]))
