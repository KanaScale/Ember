"""Compile TP row reads once. Each new local worker group gets a private memfd."""
import ctypes as ct
from hashlib import sha256
import json
import mmap
import os
import struct
from pathlib import Path

from .weight_transfer import READ, SLOT_BYTES

# Per record: gather a row stripe, acquire the slot, publish the completed block.
GATHER, ACQUIRE, PUBLISH = 1, 2, 4


def compile_archive(archive, target):
    group = json.loads((archive / 'complete.json').read_bytes())['execution_plan']['payload']['group']
    transfers = group['weight_transfers']
    width = len(transfers)
    if width < 2 or width > 1024:
        raise ValueError('cooperative reads require multiple local ranks')
    records = []
    for rank, digest in enumerate(transfers):
        data = (archive / f'rank_{rank}' / 'weight-transfer.bin').read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError('TP transfer digest differs from SAVE')
        header, body = data.split(b'\n', 1)
        version, owner, world, source, _, slot, _ = json.loads(header)
        if rank == 0:
            common = source
        if (version, owner, world, source, slot) != (1, rank, width, common, SLOT_BYTES):
            raise ValueError('incompatible TP transfer headers')
        records.append(list(READ.iter_unpack(body)))
    flags = bytearray(len(records[0]))
    active = False
    for i, peers in enumerate(zip(*records, strict=True)):
        dst, n, row, pitch, file, off, pair, _, copy = peers[0]
        # All ranks must alternate the same slots at the same record boundaries.
        if any(p[:2] != (dst, n) or p[-1] != copy or bool(p[2]) != bool(row) for p in peers):
            raise ValueError('TP slot boundaries differ')
        if (row and pitch == width * row and not pair and n % row == 0
                and all(p[2:7] == (row, pitch, file, off + r*row, 0) for r,p in enumerate(peers))):
            flags[i] = GATHER if active else GATHER | ACQUIRE
            active = True
        if active and copy:
            flags[i] |= PUBLISH
            active = False
    if active or not any(flags):
        raise ValueError('no complete cooperative TP blocks')
    payload = json.dumps(dict(version=1, transfers=transfers, flags=flags.hex()),
                         separators=(',', ':')).encode()
    with target.open('xb') as f:
        f.write(sha256(payload).hexdigest().encode() + b'\n' + payload)


def open_group(path, transfers):
    digest, data = Path(path).read_bytes().split(b'\n', 1)
    plan = json.loads(data)
    if (sha256(data).hexdigest().encode() != digest or plan['version'] != 1
            or tuple(plan['transfers']) != tuple(transfers) or len(transfers) < 2):
        raise ValueError('cooperative read plan differs from execution archive')
    if os.getenv('EMBER_WEIGHT_WC') == '1':
        raise ValueError('cooperative slots use registered shared memory, incompatible with WC')
    flags = bytes.fromhex(plan['flags'])
    # Control cache line, immutable flags, page-aligned double buffers per rank.
    fd = os.memfd_create('ember-tp-read')
    try:
        start = (64 + len(flags) + 4095) & ~4095
        os.ftruncate(fd, start + 2 * len(transfers) * SLOT_BYTES)
        data = struct.pack('<Q', len(flags)) + flags
        if os.pwrite(fd, data, 56) != len(data):
            raise OSError('short TP plan write')
        return os.fdopen(fd, 'r+b', buffering=0)
    except BaseException:
        os.close(fd)
        raise


class TPRead(ct.Structure):
    """The mapping outlives both reader and DMA. Only the local slots are pinned."""
    _fields_ = [('control', ct.c_void_p), ('slots', ct.c_void_p),
                ('rank', ct.c_size_t), ('width', ct.c_size_t), ('count', ct.c_size_t),
                ('capacity', ct.c_size_t), ('calls', ct.c_size_t), ('shared', ct.c_size_t),
                ('blocks', ct.c_size_t), ('sync', ct.c_double), ('read', ct.c_double)]

    @classmethod
    def attach(cls, reader, capacity):
        fd = os.environ.pop('EMBER_TP_READ_FD', None)
        if fd is None:
            return None
        with os.fdopen(int(fd), 'r+b', buffering=0) as handle:
            mapping = mmap.mmap(handle.fileno(), 0)
        if capacity != SLOT_BYTES or not reader.transfer_sha256 or not 0 <= reader.rank < reader.width or reader.width < 2:
            raise ValueError('TP reads require the packed SAVE transfer plan')
        control = ct.addressof(ct.c_char.from_buffer(mapping))
        start = len(mapping) - 2 * reader.width * capacity
        if start < 4096:
            raise ValueError('invalid TP staging size')
        result = cls(control, control + start, reader.rank, reader.width, 0, capacity)
        result.mapping = mapping
        result.start = start
        return result

    def bind(self, count):
        if count > self.start - 64 or struct.unpack_from('<Q', self.mapping, 56)[0] != count:
            raise ValueError('invalid TP record count')
        self.count = count
        return ct.byref(self)

    def metrics(self):
        return dict(tp_cooperative=True, tp_preadv_calls=self.calls, tp_shared_bytes=self.shared,
                    tp_shared_blocks=self.blocks, tp_sync_seconds=self.sync, tp_read_seconds=self.read)

    def provider(self, library):
        import torch
        from ember.resources.resource_runtime import Allocation, TensorSlotProvider
        lib = ct.CDLL(library)
        self.address = self.slots + 2 * self.rank * self.capacity
        if lib.cudaHostRegister(ct.c_void_p(self.address), ct.c_size_t(2*self.capacity), 0):
            raise RuntimeError('registering TP staging slots failed')
        self.lib = lib
        group = self

        class Slots(TensorSlotProvider):
            def allocate(self, spec, scope):
                offset = group.start + (2 * group.rank + len(self.tensors)) * group.capacity
                owner = torch.frombuffer(group.mapping, dtype=torch.uint8, count=spec.nbytes,
                                         offset=offset).view(getattr(torch, spec.dtype))
                self.tensors[spec.name] = owner
                return Allocation(owner.data_ptr(), spec.nbytes, owner, scope)

        return Slots('cpu', pin_memory=True)

    def unregister(self):
        if self.lib.cudaHostUnregister(ct.c_void_p(self.address)):
            raise RuntimeError('unregistering TP staging slots failed')


if __name__ == '__main__':
    import sys
    compile_archive(Path(sys.argv[1]), Path(sys.argv[2]))
