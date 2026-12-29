"""Two bounded host slots and one CUDA submitter for checkpoint H2D.

Slot ownership returns after the H2D event; model storage is never replaced.
"""
from collections import deque
from queue import Empty, Queue
from threading import Event, Thread, current_thread
import time
import os

import torch

from .weight_transfer import SLOT_BYTES



class WeightPipeline:
    def __init__(self, model, shards, *, chunk_bytes=SLOT_BYTES, scope=None, native_library=None,
                 replica_group=None, read_files=False, weight_layout=None, mapped=None):
        self.mapped = mapped
        if mapped is not None and (not native_library or not read_files or replica_group is not None
                or 'EMBER_TP_READ_FD' in os.environ or chunk_bytes != SLOT_BYTES
                or any(os.getenv(k) == '1' for k in ('EMBER_WEIGHT_WC', 'EMBER_WEIGHT_ASYNC_SUBMIT'))):
            raise ValueError('mapped DMA requires an independent native file transfer')
        self.weight_layout = weight_layout
        if weight_layout is None:
            self.parameters = dict(model.named_parameters())
            parameter = next(iter(self.parameters.values()))
            self.cuda = parameter.is_cuda
            dtype = parameter.dtype
            self.elements = chunk_bytes // parameter.element_size()
            if self.elements < max(p.shape[-1] if p.ndim > 1 else 1 for p in self.parameters.values()):
                raise ValueError("weight staging slot must hold at least one checkpoint row")
        else:
            if not (native_library and read_files and shards.host_plan and replica_group is None):
                raise ValueError('root transfer requires a prepared native checkpoint plan')
            self.parameters = None
            self.cuda = weight_layout.bound.bind('weights.storage')[0].is_cuda
            dtype = torch.bfloat16
            self.elements = chunk_bytes // 2
        if native_library and not self.cuda:
            raise ValueError('native transfer requires CUDA parameters')
        self.native_library = native_library
        self.read_files = read_files
        self.replica_group = replica_group
        from ember.resources.resource_schema import ResourceSpec, ResourceUse, OperationSpec
        from ember.resources.resource_manifest import StorageSpec
        from ember.resources.resource_plan import compile_plan
        from ember.resources.resource_runtime import BoundResourceSet, TensorSlotProvider
        if scope is None:
            import uuid
            from ember.bindings.binding_identity import BindingScope
            scope = BindingScope(0,1,'weight-staging',uuid.uuid4().hex,0,f'process:{os.getpid()}','host-v1')
        resources, operations = [], []
        for i in range(2 if mapped is None else 0):
            name = f'weight.host.{i}'
            resources.append(ResourceSpec(name,'weight-loader',
                StorageSpec(name,self.elements*dtype.itemsize,str(dtype).removeprefix('torch.'),
                            initialization='workspace'),scope='execution',address='indirect'))
            operations += [OperationSpec(f'{name}.fill',(ResourceUse(name,'discard_write',produces='chunk'),)),
                           OperationSpec(f'{name}.h2d',(ResourceUse(name,'read',reads='chunk'),),after=(f'{name}.fill',))]
        self.tp = None
        if 'EMBER_TP_READ_FD' in os.environ:
            from .tp_read import TPRead
            if not native_library or not read_files or replica_group is not None:
                raise ValueError('TP group slots require planned file reads')
            self.tp = TPRead.attach(shards, chunk_bytes)
            provider = self.tp.provider(native_library)
        elif native_library and read_files and os.environ.get('EMBER_WEIGHT_WC') == '1':
            from .native_weights import write_combined_slots
            provider = write_combined_slots(native_library)
        else:
            provider = TensorSlotProvider('cpu', pin_memory=self.cuda)
        self.resources = BoundResourceSet(compile_plan(resources, operations), scope, provider)
        self.slots = [self.resources.bind(r.id)[0] for r in resources]
        self.events = [torch.cuda.Event() for _ in self.slots] if self.cuda else []
        self.free, self.ready = Queue(), Queue()
        for i in range(len(self.slots)):
            self.free.put(i)
        self.cancel = Event()
        self.shards = shards
        self.inflight = deque()
        self.metrics = {"host_prepare_seconds": 0.0, "copy_submit_seconds": 0.0,
                        "copy_wait_seconds": 0.0, "bytes": 0, "chunks": 0,
                        "host_staging_bytes": len(self.slots) * self.elements * dtype.itemsize}
        self.metrics['resource_contract'] = self.resources.plan.description()
        self.metrics['host_staging_live_bytes'] = self.metrics['host_staging_bytes']
        self.profile = os.environ.get('EMBER_WEIGHT_PROFILE') == '1'
        if self.profile:
            self.metrics.update(producer_slot_wait_seconds=0.0, consumer_ready_wait_seconds=0.0,
                                slice_seconds=0.0, host_copy_seconds=0.0,
                                producer_minor_faults=0, producer_major_faults=0)
        self.thread = Thread(target=self._produce, name="ember-weight-reader", daemon=True)
        self.started = False
        self.transfer_thread = None
        self.transfer_error = None
        self.prepared_transfer = None

    def start(self):
        self.started_at = time.perf_counter()
        self.metrics['reader_start_monotonic'] = self.started_at
        if self.native_library and self.read_files:
            from .native_weights import prepare_plan
            try:
                self.prepared_transfer = prepare_plan(self)
                if (self.weight_layout is not None or self.tp is not None or self.mapped is not None) and self.prepared_transfer is None:
                    raise ValueError('root transfer requires native plan support')
            except BaseException:
                self.close()
                raise
        self.started = True
        self.thread.start()
        return self

    def start_transfer(self, device):
        stream = torch.cuda.Stream(device=device)
        def transfer():
            try:
                torch.cuda.set_device(device)
                with torch.cuda.stream(stream):
                    self.consume()
            except BaseException as error:
                self.transfer_error = error
        self.transfer_thread = Thread(target=transfer, name="ember-weight-h2d", daemon=True)
        self.transfer_thread.start()

    def finish_transfer(self):
        self.transfer_thread.join()
        if self.transfer_error is not None:
            raise self.transfer_error

    def _produce(self):
        try:
            if self.profile:
                import resource
                usage_before = resource.getrusage(resource.RUSAGE_THREAD)
            if self.native_library:
                self.ready.put(self.shards if hasattr(self.shards, "bind") else list(self.shards))
                return
            for name, rows, tensor, pad in self.shards:
                width = tensor[0].numel() if tensor.shape[0] else 1
                row_count = max(1, self.elements // width)
                # Empty vocabulary shards still require zeroing the destination.
                starts = range(0, tensor.shape[0], row_count) if tensor.shape[0] else (0,)
                for start in starts:
                    if self.profile:
                        slot_wait = time.perf_counter()
                    while not self.cancel.is_set():
                        try:
                            slot = self.free.get(timeout=0.05)
                            break
                        except Empty:
                            pass
                    else:
                        return
                    if self.profile:
                        self.metrics['producer_slot_wait_seconds'] += time.perf_counter() - slot_wait
                    began = time.perf_counter()
                    piece = tensor[start:start + row_count]
                    buffer = self.slots[slot]
                    if piece.dtype == torch.uint8:
                        buffer = buffer.view(torch.uint8)
                    host = buffer[:piece.numel()].view(piece.shape)
                    if self.profile:
                        copied = time.perf_counter()
                        self.metrics['slice_seconds'] += copied - began
                    host.copy_(piece)
                    if self.profile:
                        self.metrics['host_copy_seconds'] += time.perf_counter() - copied
                    if 'first_chunk_ready_monotonic' not in self.metrics:
                        self.metrics['first_chunk_ready_monotonic'] = time.perf_counter()
                    self.metrics["host_prepare_seconds"] += time.perf_counter() - began
                    self.ready.put((slot, name, rows, start, host, pad and start == 0))
        except BaseException as error:
            self.ready.put(error)
        finally:
            if self.profile:
                usage_after = resource.getrusage(resource.RUSAGE_THREAD)
                self.metrics['producer_minor_faults'] = usage_after.ru_minflt - usage_before.ru_minflt
                self.metrics['producer_major_faults'] = usage_after.ru_majflt - usage_before.ru_majflt
            self.ready.put(None)

    def _release_copy(self):
        slot = self.inflight.popleft()
        if self.cuda:
            began = time.perf_counter()
            self.events[slot].synchronize()
            self.metrics["copy_wait_seconds"] += time.perf_counter() - began
        self.free.put(slot)

    def consume(self):
        if not self.started:
            self.start()
        self.metrics['consumer_start_monotonic'] = time.perf_counter()
        try:
            with torch.no_grad():
                while True:
                    if self.profile:
                        ready_wait = time.perf_counter()
                    item = self.ready.get()
                    if self.profile:
                        self.metrics['consumer_ready_wait_seconds'] += time.perf_counter() - ready_wait
                    # The other slot can be produced while the previous DMA runs.
                    if self.inflight:
                        self._release_copy()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    if self.native_library:
                        from .native_weights import transfer
                        transfer(self.native_library, self, item)
                        break
                    slot, name, rows, start, host, pad = item
                    destination = self.parameters[name][rows]
                    began = time.perf_counter()
                    if pad:
                        destination.zero_()
                    destination[start:start + host.shape[0]].copy_(host, non_blocking=self.cuda)
                    if self.cuda:
                        self.events[slot].record()
                    self.inflight.append(slot)
                    self.metrics["copy_submit_seconds"] += time.perf_counter() - began
                    self.metrics["bytes"] += host.numel() * host.element_size()
                    self.metrics["chunks"] += 1
        finally:
            self.close()
        self.metrics["total_seconds"] = time.perf_counter() - self.started_at
        self.metrics['data_ready_monotonic'] = time.perf_counter()

    def close(self):
        self.cancel.set()
        if self.transfer_thread is not None and current_thread() is not self.transfer_thread:
            self.transfer_thread.join()
        while self.inflight:
            self._release_copy()
        if self.started:
            self.thread.join()
        close_shards = getattr(self.shards,'close',None)
        if close_shards is not None:
            close_shards()
        self.shards = None
        self.prepared_transfer = None
        while True:
            try:
                self.ready.get_nowait()
            except Empty:
                break
        self.slots.clear()
        self.events.clear()
        self.resources.close()
        if self.tp is not None:
            self.tp.unregister()
            self.tp = None
        self.metrics['host_staging_live_bytes'] = 0
