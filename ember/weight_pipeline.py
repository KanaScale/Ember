"""Two bounded host slots: checkpoint CPU preparation overlaps native graph builds.

Only the consuming worker submits CUDA operations. Slot ownership transfers back
to the producer after its H2D event completes; model storage is never replaced.
"""
from collections import deque
from queue import Empty, Queue
from threading import Event, Thread
import time

import torch



class WeightPipeline:
    def __init__(self, model, shards, *, chunk_bytes=64 << 20):
        self.parameters = dict(model.named_parameters())
        parameter = next(iter(self.parameters.values()))
        self.cuda = parameter.is_cuda
        self.elements = chunk_bytes // parameter.element_size()
        if self.elements < max(p.shape[-1] if p.ndim > 1 else 1 for p in self.parameters.values()):
            raise ValueError("weight staging slot must hold at least one checkpoint row")
        self.slots = [torch.empty(self.elements, dtype=parameter.dtype, pin_memory=self.cuda)
                      for _ in range(2)]
        self.events = [torch.cuda.Event() for _ in self.slots] if self.cuda else []
        self.free, self.ready = Queue(), Queue()
        for i in range(2):
            self.free.put(i)
        self.cancel = Event()
        self.shards = shards
        self.inflight = deque()
        self.metrics = {"host_prepare_seconds": 0.0, "copy_submit_seconds": 0.0,
                        "copy_wait_seconds": 0.0, "bytes": 0, "chunks": 0,
                        "host_staging_bytes": 2 * self.elements * parameter.element_size()}
        self.thread = Thread(target=self._produce, name="ember-weight-reader", daemon=True)
        self.started = False

    def start(self):
        self.started_at = time.perf_counter()
        self.metrics['reader_start_monotonic'] = self.started_at
        self.started = True
        self.thread.start()
        return self

    def _produce(self):
        try:
            for name, rows, tensor, pad in self.shards:
                width = tensor[0].numel() if tensor.shape[0] else 1
                row_count = max(1, self.elements // width)
                # Empty vocabulary shards still require zeroing the destination.
                starts = range(0, tensor.shape[0], row_count) if tensor.shape[0] else (0,)
                for start in starts:
                    while not self.cancel.is_set():
                        try:
                            slot = self.free.get(timeout=0.05)
                            break
                        except Empty:
                            pass
                    else:
                        return
                    began = time.perf_counter()
                    piece = tensor[start:start + row_count]
                    host = self.slots[slot][:piece.numel()].view(piece.shape)
                    host.copy_(piece)
                    if 'first_chunk_ready_monotonic' not in self.metrics:
                        self.metrics['first_chunk_ready_monotonic'] = time.perf_counter()
                    self.metrics["host_prepare_seconds"] += time.perf_counter() - began
                    self.ready.put((slot, name, rows, start, host, pad and start == 0))
        except BaseException as error:
            self.ready.put(error)
        finally:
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
        try:
            with torch.no_grad():
                while True:
                    item = self.ready.get()
                    # The other slot can be produced while the previous DMA runs.
                    if self.inflight:
                        self._release_copy()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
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
        while self.inflight:
            self._release_copy()
        if self.started:
            self.thread.join()
