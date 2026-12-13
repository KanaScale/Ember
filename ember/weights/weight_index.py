"""SAVE resolves checkpoint views to byte ranges. LOAD only binds file and parameter bases."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from .packed_weights import _source


def _schema(model, rank, width):
    return [rank, width, [[name, list(t.shape), str(t.dtype)] for name, t in model.named_parameters()]]


class WeightIndex:
    """Record the same validated views consumed by the SAVE weight pipeline."""
    def __init__(self, model, source, rank, width):
        self.params = dict(model.named_parameters())
        self.source = _source(source)
        self.schema = _schema(model, rank, width)
        self.ops = []
        self.pairs = {}
        self.file = None

    def add(self, path, key, bounds, name, rows, tensor, pad):
        if path != self.file:
            with path.open('rb') as f:
                size = int.from_bytes(f.read(8), 'little')
                self.header = json.loads(f.read(size))
            self.base = 8 + size
            self.file = path
        desc = self.header[key]
        src = self.base + desc['data_offsets'][0]
        param = self.params[name]
        dst = param[rows]
        if tensor.dtype != torch.bfloat16 or param.dtype != tensor.dtype or not param.is_contiguous():
            raise ValueError('weight index requires BF16 checkpoint and contiguous parameters')
        offset = (dst.storage_offset() - param.storage_offset()) * param.element_size()
        if bounds is not None:
            src += sum((s.start or 0) * stride for s, stride in zip(bounds, tensor.stride())) * 2
            count = tensor.size(0)
            width = tensor.size(1) * 2 if tensor.ndim == 2 else 2
            pitch = tensor.stride(0) * 2
        else:
            # Each expert is a separate contiguous checkpoint tensor.
            count, width = desc['shape']
            width *= 2
            pitch = width
        if dst.ndim == 5:
            # The destination alternates 32-row tiles of up and gate. Pair them
            # at SAVE, even if they come from different safetensors files.
            half = rows[2].start
            width *= 32
            offset -= half * width
            pair = self.pairs.setdefault((name, offset), [None, None])
            if pair[half] is not None or count % 32 or dst.stride(1) * dst.element_size() != 2 * width:
                raise ValueError('invalid interleaved expert layout')
            pair[half] = [path.name, src]
            if all(pair):
                self.ops.append([*pair[0], name, offset, count // 32, 2 * width, width, 0, pair[1]])
                del self.pairs[name, offset]
            return
        if not dst.is_contiguous() or (not pad and dst.nbytes != tensor.nbytes):
            raise ValueError('unsupported indexed destination')
        self.ops.append([path.name, src, name, offset, count, width, pitch, dst.nbytes - tensor.nbytes, None])

    def write(self, archive):
        if self.pairs:
            raise ValueError('incomplete expert pair')
        data = json.dumps([1, self.schema, self.source, self.ops], separators=(',', ':')).encode()
        (archive / 'weight-index.json').write_bytes(data)
        from .replica_gather import stripe_unit
        return dict(sha256=sha256(data).hexdigest(), descriptors=len(self.ops), bytes=len(data),
                    stripe_unit=stripe_unit(self.ops))


class IndexedWeights:
    def __init__(self, archive, source, model, rank, width, expected):
        self.archive, self.source = archive, Path(source)
        self.model, self.rank, self.width = model, rank, width
        self.expected = expected

    def bind(self, capacity):
        entries, gates, _ = self._bind(capacity, file_reads=False)
        return entries, gates

    def bind_files(self, capacity):
        return self._bind(capacity, file_reads=True)

    def close(self):
        for file in getattr(self, '_readers', ()):
            file.close()

    def _bind(self, capacity, *, file_reads):
        from .native_weights import FileSpan, Shard
        import ctypes as ct
        data = (self.archive / 'weight-index.json').read_bytes()
        if sha256(data).hexdigest() != self.expected:
            raise ValueError('weight index checksum differs from SAVE')
        version, schema, source, ops = json.loads(data)
        if version != 1 or schema != _schema(self.model, self.rank, self.width) or source != _source(self.source):
            raise ValueError('weight index differs from model or checkpoint')
        spans = None
        if file_reads:
            # Keep descriptors alive through the final native transfer. The
            # pipeline closes them on both successful and failed consumption.
            spans = (FileSpan * len(ops))()
            self._readers = []
            files = {}
            for name, size, _ in source['shards']:
                reader = (self.source / name).open('rb', buffering=0)
                self._readers.append(reader)
                files[name] = (reader.fileno(), size)
        else:
            self.files = {name: torch.from_file(str(self.source / name), size=size, dtype=torch.uint8)
                          for name, size, _ in source['shards']}
            files = {name: (buf.data_ptr(), buf.nbytes) for name, buf in self.files.items()}
        params = dict(self.model.named_parameters())
        entries = (Shard * len(ops))()
        gates = ((FileSpan if file_reads else ct.c_void_p) * len(ops))()
        paired = False
        for i, (key, start, name, offset, n, width, pitch, pad, pair) in enumerate(ops):
            (base, size), param = files[key], params[name]
            span = (n - 1) * pitch + (pitch if pair else width) if n else 0
            if (min(start, offset, n, pad) < 0 or not 0 < width <= capacity or pitch <= 0
                    or start + span > size or offset + n * width + pad > param.nbytes
                    or (file_reads and not pair and pitch < width) or not param.is_contiguous()):
                raise ValueError('weight index outside source or destination')
            if pair:
                (gate, length), pos = files[pair[0]], pair[1]
                if pos < 0 or pos + span > length or pitch * 2 != width:
                    raise ValueError('invalid expert pair in weight index')
                gates[i] = FileSpan(gate, pos) if file_reads else gate + pos
                paired = True
            if file_reads:
                spans[i] = FileSpan(base, start)
            entries[i] = Shard(None if file_reads else base + start,
                               param.data_ptr() + offset, n, width, pitch, pad)
        return entries, gates if paired else None, spans
