"""SAVE resolves checkpoint views to byte ranges. LOAD only binds file and parameter bases."""
from hashlib import sha256
import json
import time
from pathlib import Path

from .packed_weights import _source


def _schema(model, rank, width):
    return [rank, width, [[name, list(t.shape), str(t.dtype)] for name, t in model.named_parameters()]]


class WeightIndex:
    """Record the same validated views consumed by the SAVE weight pipeline."""
    def __init__(self, model, source, rank, width):
        self.params = dict(model.named_parameters())
        self.layout = getattr(model, 'weight_layout', None)
        self.source = _source(source)
        self.schema = _schema(model, rank, width)
        self.ops = []
        self.pairs = {}
        self.file = None

    def add(self, path, key, bounds, name, rows, tensor, pad):
        import torch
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
        if tensor.dtype not in (torch.bfloat16, torch.uint8) or param.dtype != tensor.dtype or not param.is_contiguous():
            raise ValueError('weight index requires BF16 or uint8 checkpoint and contiguous parameters')
        offset = (dst.storage_offset() - param.storage_offset()) * param.element_size()
        item = tensor.element_size()
        if bounds is not None:
            src += sum((s.start or 0) * stride for s, stride in zip(bounds, tensor.stride())) * item
            count = tensor.size(0)
            width = tensor.size(1) * item if tensor.ndim == 2 else item
            pitch = tensor.stride(0) * item
        else:
            # Each expert is a separate contiguous checkpoint tensor.
            count, width = desc['shape']
            width *= item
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
        info = dict(sha256=sha256(data).hexdigest(), descriptors=len(self.ops), bytes=len(data),
                    stripe_unit=stripe_unit(self.ops))
        if self.layout is not None:
            from .weight_transfer import write_plan
            start = time.perf_counter()
            info['transfer'] = write_plan(archive, self.layout, self)
            info['transfer']['seconds'] = time.perf_counter() - start
        return info


class IndexedWeights:
    def __init__(self, archive, source, model, rank, width, expected, transfer_sha256=None):
        self.archive, self.source = archive, Path(source)
        self.model, self.rank, self.width = model, rank, width
        self.expected = expected
        self.transfer_sha256 = transfer_sha256
        self.timings = {}
        self.host_plan = None

    def _read(self, name, expected):
        start = time.perf_counter()
        data = (self.archive / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'{name} checksum differs from SAVE')
        self.timings['index_read'] = time.perf_counter() - start
        return data

    def _open_files(self, source):
        start = time.perf_counter()
        if source != _source(self.source):
            raise ValueError('weight index differs from checkpoint')
        self.timings['source_check'] = time.perf_counter() - start
        start = time.perf_counter()
        self._readers = []
        files = {}
        for name, size, _ in source['shards']:
            reader = (self.source / name).open('rb', buffering=0)
            self._readers.append(reader)
            files[name] = (reader.fileno(), size)
        self.timings['file_open'] = time.perf_counter() - start
        return files

    def _read_plan(self, capacity, views):
        from .weight_transfer import READ
        data = self._read('weight-transfer.bin', self.transfer_sha256)
        header, _, records = data.partition(b'\n')
        version, rank, width, source, saved, slot, descriptors = json.loads(header)
        if ((version, rank, width, slot) != (1, self.rank, self.width, capacity)
                or saved != views or not records or len(records) % READ.size):
            raise ValueError('weight transfer plan differs from packed layout or slot')
        return records, len(records) // READ.size, descriptors, source

    def _file_table(self, source):
        from .native_weights import FileSpan
        try:
            files = self._open_files(source)
        except BaseException:
            self.close()
            raise
        return (FileSpan * len(files))(*(FileSpan(*f) for f in files.values()))

    def prepare_host(self, capacity, views):
        """Verified descriptors and open files only. No GPU, parameters or model."""
        records, count, descriptors, source = self._read_plan(capacity, views)
        self.host_plan = (records, count, descriptors, self._file_table(source), capacity, views)
        self.timings['files_ready_monotonic'] = time.perf_counter()

    def bind_plan(self, capacity, params, layout=None):
        if layout is None:
            layout = self.model.weight_layout
        if self.host_plan is None:
            records, count, descriptors, source = self._read_plan(capacity, layout.views)
        else:
            records, count, descriptors, table, slot, views = self.host_plan
            if slot != capacity or views != layout.views:
                raise ValueError('prebound weight layout differs from SAVE')
        start = time.perf_counter()
        storage, offset = layout.bound.bind('weights.storage')
        base = storage.data_ptr() + offset
        if params is not None:
            for name, param in params.items():
                view = layout.views[name]
                if (param.data_ptr() != base + view['offset'] or not param.is_contiguous()
                        or list(param.shape) != view['shape'] or str(param.dtype) != view['dtype']):
                    raise ValueError('live parameter differs from packed weight view')
        self.timings['layout_check'] = time.perf_counter() - start
        if self.host_plan is None:
            table = self._file_table(source)
            self.timings['files_ready_monotonic'] = time.perf_counter()
        return records, count, base, storage.nbytes - offset, table, descriptors

    def bind(self, capacity):
        entries, gates, _ = self._bind(capacity, file_reads=False)
        return entries, gates

    def bind_files(self, capacity):
        return self._bind(capacity, file_reads=True)

    def close(self):
        self.host_plan = None
        for file in getattr(self, '_readers', ()):
            file.close()

    def _bind(self, capacity, *, file_reads):
        from .native_weights import FileSpan, Shard
        import ctypes as ct
        data = self._read('weight-index.json', self.expected)
        start = time.perf_counter()
        version, schema, source, ops = json.loads(data)
        if version != 1 or schema != _schema(self.model, self.rank, self.width):
            raise ValueError('weight index differs from model')
        self.timings['layout_check'] = time.perf_counter() - start
        spans = None
        if file_reads:
            # Keep descriptors alive through the final native transfer. The
            # pipeline closes them on both successful and failed consumption.
            spans = (FileSpan * len(ops))()
            files = self._open_files(source)
        else:
            if source != _source(self.source):
                raise ValueError('weight index differs from checkpoint')
            import torch
            self.files = {name: torch.from_file(str(self.source / name), size=size, dtype=torch.uint8)
                          for name, size, _ in source['shards']}
            files = {name: (buf.data_ptr(), buf.nbytes) for name, buf in self.files.items()}
        descriptor_start = time.perf_counter()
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
        self.timings['descriptors'] = time.perf_counter() - descriptor_start
        return entries, gates if paired else None, spans
