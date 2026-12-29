"""Submit an authenticated SAVE plan before torch import. One lease per DMA generation."""
import ctypes as ct
import os
import sys
import time

from .native_weights import FileSpan, Stats, transfer_options
from .weight_index import IndexedWeights
from .weight_transfer import SLOT_BYTES
from .weight_vmm import BACKING


class LoadStats(ct.Structure):
    _fields_ = [('io', Stats)] + [(k, ct.c_double) for k in
                ('map_begin', 'mapped', 'read', 'first', 'drained', 'finish')] + [
                ('span', ct.c_size_t), ('granule', ct.c_size_t)]


def _api(lib):
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.ember_load_start.argtypes = [ptr, size, size, ct.c_int, ct.c_char_p, size, size,
                                      ct.c_int, ct.POINTER(FileSpan), size]
    lib.ember_load_start.restype = ptr
    lib.ember_load_admit.argtypes = [ptr]
    lib.ember_load_admit.restype = None
    lib.ember_load_adopt.argtypes = [ptr, ct.POINTER(size), ct.POINTER(size), ct.POINTER(ct.c_double)]
    lib.ember_load_finish.argtypes = [ptr, ct.POINTER(LoadStats)]
    lib.ember_load_close.argtypes = [ptr]
    lib.ember_load_close.restype = None


class NativeLoad:
    """Same graph readiness fence as WeightPipeline. The native job owns the
    mapping until adopt(), then borrows it from WeightVMM until the stream drains.
    """
    started = True

    def __init__(self, primary, archive, config, plan, rank, layout, *, hold=False, layers=None):
        if layout.backing != BACKING or layout.expected_base != BACKING['address']:
            raise ValueError('native LOAD requires a fixed weight VMM SAVE')
        self.base = layout.expected_base
        self.size = layout.plan.slots[0].nbytes
        self.fresh = layout.mapping is None
        if not self.fresh and (layout.mapping.mapped or layout.mapping.base != self.base
                               or layout.mapping.size < self.size):
            raise ValueError('native LOAD requires parked weight storage')
        self.lib = primary.lib
        _api(self.lib)
        threads = int(os.environ.get('EMBER_WEIGHT_CPU_THREADS', os.environ.get('EMBER_WORKER_CPU_THREADS', '1')))
        if threads < 1:
            raise ValueError('native LOAD requires positive reader width')
        self.reader = reader = IndexedWeights(archive, config.model, None, rank, config.world_size,
                                               plan.weight_indices[rank], plan.weight_transfers[rank])
        self.handle = self.tp = None
        try:
            reader.prepare_host(SLOT_BYTES, layout.views)
            data, count, descriptors, table, slot, _ = reader.host_plan
            self.metrics = dict(native_bootstrap=True, native=True, indexed=True, file_reads=True,
                                transfer_plan=True, reader_threads=threads, planned_fragments=count,
                                **transfer_options(self.lib),
                                native_descriptors=descriptors, host_staging_bytes=2*slot,
                                host_staging_live_bytes=2*slot, bind_stages=reader.timings,
                                reader_start_monotonic=time.perf_counter(), before_torch='torch' not in sys.modules)
            # reader.host_plan retains the immutable bytes, fd table and open files
            # through the native join, including on cancellation.
            self.handle = self.lib.ember_load_start(primary.handle, self.base, self.size, self.fresh,
                                                     data, count, slot, threads, table, len(table))
            if not self.handle:
                raise RuntimeError('cannot start native LOAD')
            if 'EMBER_TP_READ_FD' in os.environ:
                from .tp_read import TPRead
                self.tp = TPRead.attach(reader, slot)
                self.lib.ember_load_set_tp.argtypes = [ct.c_void_p, ct.POINTER(TPRead)]
                self.lib.ember_load_set_tp.restype = None
                self.lib.ember_load_set_tp(self.handle, self.tp.bind(count))
            if layers:
                indices = sorted({index for _, index in layers})
                records = (ct.c_size_t * len(indices))(*indices)
                self.lib.ember_load_layers.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t), ct.c_size_t]
                self.lib.ember_load_wait_layer.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
                if indices[-1] > count or self.lib.ember_load_layers(self.handle, records, len(indices)):
                    raise ValueError('invalid native layer milestones')
                self.cuts = [(end, indices.index(i)) for end, i in layers]
                self.metrics['layer_records'] = layers
            if not hold:
                self.admit()
        except BaseException:
            self.close()
            raise

    def wait_layer(self, index, stream):
        if self.lib.ember_load_wait_layer(self.handle, index, stream.cuda_stream):
            raise RuntimeError('incomplete progressive weight transfer')

    def admit(self):
        self.metrics['admit_monotonic'] = time.perf_counter()
        self.lib.ember_load_admit(self.handle)

    def adopt(self, mapping, nbytes):
        if nbytes != self.size or mapping.mapped or bool(mapping.base) == self.fresh:
            raise ValueError('native LOAD weight reservation changed')
        span, granule, stamp = ct.c_size_t(), ct.c_size_t(), ct.c_double()
        e = self.lib.ember_load_adopt(self.handle, ct.byref(span), ct.byref(granule), ct.byref(stamp))
        if e:
            raise RuntimeError(f'native weight mapping failed: {e}')
        mapping.base = mapping.live_base = self.base
        mapping.size = mapping.live_size = span.value
        mapping.granule = granule.value
        mapping.mapped = True
        mapping.generation += 1
        self.metrics.update(adopt_monotonic=time.perf_counter(), mapped_monotonic=stamp.value)
        return stamp.value

    def finish_transfer(self):
        stats = LoadStats()
        try:
            error = self.lib.ember_load_finish(self.handle, ct.byref(stats))
            if error:
                raise RuntimeError(f'native planned weight transfer failed: {error}')
            if self.tp is not None:
                self.metrics.update(self.tp.metrics())
            io = stats.io
            self.metrics.update(bytes=io.bytes, chunks=io.chunks, host_prepare_seconds=io.fill,
                                copy_submit_seconds=io.submit, copy_wait_seconds=io.wait,
                                map_begin_monotonic=stats.map_begin, read_dispatch_monotonic=stats.read,
                                first_h2d_monotonic=stats.first, dma_done_monotonic=stats.drained,
                                data_ready_monotonic=stats.finish, total_seconds=stats.finish-stats.map_begin)
        finally:
            self.close()

    # GraphManager consumes a started external producer at the same fence.
    consume = finish_transfer

    def close(self):
        if self.handle:
            self.lib.ember_load_close(self.handle)
            self.handle = self.tp = None
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if hasattr(self, 'metrics'):
            self.metrics['host_staging_live_bytes'] = 0
