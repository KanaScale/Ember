"""A current-process symmetric-memory collective, prepared before graph work.

Uses PyTorch's symmetric-memory APIs directly. Gloo only exchanges setup and
readiness state; model reductions execute GPU kernels captured by Foundry.
"""
import time
from ember.execution.capabilities import SMALL_REDUCTION_BYTES, reduction_backend, small_reduction
import torch
from contextlib import contextmanager
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm


def flat_storage(elements, dtype, direct):
    if not direct:
        return symm.empty(elements, dtype=dtype, device='cuda')
    # Same allocator, device and pool as symm.empty. Packed storage is always
    # one-dimensional with unit stride, so no symbolic shape inference.
    device = torch.device('cuda')
    allocate = symm._SymmetricMemory.empty_strided_p2p
    if symm._should_use_implicit_mempool():
        with torch.cuda.use_mem_pool(symm.get_mem_pool(device)):
            return allocate((elements,), (1,), dtype, device)
    return allocate((elements,), (1,), dtype, device)


class Collective:
    reduce_norm = None
    flat_binding = False
    def __init__(self, group, capacity, dtype=torch.bfloat16, *, fastpath=False, gather_capacity=0,
                 push_reduce=False, borrow_reduce_output=False, gather_dtype=None,
                 prefill_borrow_reduce_output=False, pack_gather=False, topology=None, ep_one_shot=False,
                 algorithm=None):
        self.group = group
        self.rank, self.world_size = topology or (dist.get_rank(group), dist.get_world_size(group))
        self.algorithm = algorithm or reduction_backend(self.world_size)
        if self.algorithm != reduction_backend(self.world_size):
            raise ValueError('reduction plan does not match worker topology')
        self.small = small_reduction(self.algorithm, fastpath, ep_one_shot, push_reduce)
        self.multicast_gather = False
        self.capacity = capacity
        self.dtype = dtype
        self.gather_dtype = gather_dtype or dtype
        self.fastpath = fastpath
        self.ep_one_shot = ep_one_shot
        self.use_push = push_reduce
        self.borrow_reduce_output = borrow_reduce_output
        self.prefill_borrow_reduce_output = prefill_borrow_reduce_output
        self.push = None
        self.gather_capacity = gather_capacity
        self.pack_gather = pack_gather
        self.gather_buffer = self.gather_handle = None
        self.buffer = None
        self.handle = None
        self.ready = False
        self.stream = torch.cuda.Stream() if topology is None else None

    def routes(self):
        gather = 'local' if self.world_size == 1 else 'none'
        if self.world_size > 1 and self.gather_capacity:
            gather = 'multimem' if self.multicast_gather else 'two_shot'
        return dict(reduction=self.algorithm, small_reduction=self.small,
                    small_limit_bytes=SMALL_REDUCTION_BYTES if self.small != self.algorithm else 0,
                    gather=gather, packed=self.pack_gather, reduce_norm=self.reduce_norm is not None)

    def bind_group(self, group):
        # Meta layers already hold this object and use its rank for vocab slices.
        if self.stream is not None or (self.rank, self.world_size) != (dist.get_rank(group), dist.get_world_size(group)):
            raise RuntimeError("Worker group does not match the unbound model topology")
        self.group = group
        self.stream = torch.cuda.Stream()

    def _image_layout(self):
        if not (self.world_size > 1 and self.fastpath and self.pack_gather and self.gather_capacity
                and self.dtype == torch.bfloat16 and self.gather_dtype == torch.float32
                and not self.use_push):
            raise ValueError('communication image requires packed symmetric TP buffers')
        offset = (self.capacity + 7) // 8 * 8
        return dict(width=self.world_size, algorithm=self.algorithm, small=self.small,
                    row_elements=self.capacity, gather_elements=self.gather_capacity,
                    offset=offset, elements=offset + 2 * self.gather_capacity)

    def prepare(self, *, saved=None, record=False):
        if self.buffer is not None:
            raise RuntimeError("communication resources cannot be prepared twice")
        self.prepare_seconds = {}
        if self.world_size == 1:
            self.buffer = torch.zeros(self.capacity, dtype=self.dtype, device="cuda")
            self.ready = True
            return
        start = time.perf_counter()
        if saved is not None or record:
            from foundry import get_current_alloc_offset
            layout = self._image_layout()
            if saved is not None and saved['layout'] != layout:
                raise ValueError('symmetric memory layout differs from SAVE')
        if self.pack_gather:
            # One rendezvous per serial collective stream. Reserve a disjoint,
            # 16-byte aligned tail for the vocabulary candidate packets.
            if saved is not None:
                offset, elements = saved['layout']['offset'], saved['layout']['elements']
            else:
                offset = (self.capacity + 7) // 8 * 8
                elements = offset + 2 * self.gather_capacity
            storage = flat_storage(elements, self.dtype, self.flat_binding)
            self.buffer = storage[:self.capacity]
            self.gather_buffer = storage[offset:].view(self.gather_dtype)
        else:
            storage = self.buffer = flat_storage(self.capacity, self.dtype, self.flat_binding)
        allocated = time.perf_counter()
        self.handle = symm.rendezvous(storage, self.group.group_name)
        bound = time.perf_counter()
        storage.zero_()
        if saved is None:
            torch.cuda.synchronize()
            dist.barrier(self.group)
        cleared = time.perf_counter()
        if self.algorithm == "multimem" and not self.handle.multicast_ptr:
            raise RuntimeError("multimem requires multicast-capable NVLink symmetric memory")
        self.ready = True
        if self.pack_gather:
            self.gather_handle = self.handle
        elif self.gather_capacity:
            self.gather_buffer = flat_storage(self.gather_capacity, self.gather_dtype, self.flat_binding)
            self.gather_handle = symm.rendezvous(self.gather_buffer, self.group.group_name)
            self.gather_buffer.zero_()
            torch.cuda.synchronize()
            dist.barrier(self.group)
        if self.gather_capacity:
            self.multicast_gather = bool(self.gather_handle.multicast_ptr)
        if self.use_push:
            from .push_collective import PushReduction
            self.push = PushReduction(self.group, self.rank, self.world_size, flat=self.flat_binding)
        gathered = time.perf_counter()
        if saved is not None:
            # Always bind fresh peers and signal pads. Only SAVE exercises the
            # kernels. No reader precedes the reset/Ready synchronization.
            # The CUDA caching allocator acquires a stream-local segment for
            # the three temporary outputs. Recreate their overlapping lifetimes
            # without running a collective or reading pending weights.
            if get_current_alloc_offset() != saved['start_offset']:
                raise ValueError('communication allocation start differs from SAVE')
            with torch.cuda.stream(self.stream):
                torch.empty_like(self.buffer[:8])
                packet = torch.empty((1, 4), dtype=self.gather_dtype, device='cuda')
                torch.empty((self.world_size, 1, 4), dtype=self.gather_dtype, device='cuda')
                del packet
            if (self.routes() != saved['routes'] or self.pointers() != saved['pointers']
                    or get_current_alloc_offset() != saved['ready_offset']):
                raise ValueError('communication mapping or allocator cursor differs from SAVE')
            self.prepare_seconds.update(allocate=allocated - start, rendezvous=bound - allocated,
                                        clear=cleared - bound, gather=gathered - cleared, warmup=0.0)
            return
        if record:
            before = get_current_alloc_offset()
        # Exercise collective kernels before capture or legacy restore.
        with torch.cuda.stream(self.stream):
            self._reduce(self.buffer[:8])
            if self.fastpath:
                torch.ops.symm_mem.one_shot_all_reduce(self.buffer[:8], "sum", self.group.group_name)
            if self.push is not None:
                self.push.reduce(self.buffer[:8])
            if self.gather_capacity:
                width = 8 if self.gather_dtype == torch.bfloat16 else 4
                self.all_gather(torch.zeros((1, width), device='cuda', dtype=self.gather_dtype))
        torch.cuda.synchronize()
        dist.barrier(self.group)
        self.prepare_seconds.update(allocate=allocated - start, rendezvous=bound - allocated,
                                    clear=cleared - bound, gather=gathered - cleared,
                                    warmup=time.perf_counter() - gathered)
        if record:
            end = get_current_alloc_offset()
            self.image_plan = dict(layout=layout, routes=self.routes(), pointers=self.pointers(),
                                   start_offset=before, ready_offset=end)

    def _reduce(self, value):
        if self.algorithm == "multimem":
            torch.ops.symm_mem.multimem_all_reduce_(value, "sum", self.group.group_name)
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(value, "sum", self.group.group_name)

    def route_buffer(self,shape,hidden):
        # The ordered INT8 layouts reserve one FP32 vector per route.
        return self.buffer.view(torch.float32)[:shape.numel()*hidden].view(*shape,hidden)

    def reduce_expert_groups(self, value, *, staged=False):
        stage = self.buffer.view(torch.float32)[:value.numel()]
        if not staged:
            stage.copy_(value.view(-1))
        self._reduce(stage)
        return stage.view_as(value)

    def all_reduce(self, value):
        if self.world_size == 1:
            return value
        # The worker owns the stream and sizes storage for the largest model bucket.
        if self.push is not None and value.numel() * value.element_size() <= self.push.limit_bytes:
            return self.push.reduce(value)
        stage = self.buffer[:value.numel()]
        if self.small == 'one_shot' and value.numel() * value.element_size() <= SMALL_REDUCTION_BYTES:
            return torch.ops.symm_mem.one_shot_all_reduce_copy(
                stage, value.reshape(-1), "sum", self.group.group_name).view(value.shape)
        stage.copy_(value.reshape(-1))
        if self.small == 'multimem_one_shot' and value.numel() * value.element_size() <= SMALL_REDUCTION_BYTES:
            return torch.ops.symm_mem.multimem_one_shot_all_reduce(stage, "sum", self.group.group_name).view_as(value)
        return self._finish_reduce(stage, value.shape)

    def _finish_reduce(self, stage, shape, *, borrow=False):
        if self.world_size == 1:
            output = stage.view(shape)
            return output if borrow else output.clone()
        if self.push is not None and stage.numel() * stage.element_size() <= self.push.limit_bytes:
            return self.push.reduce(stage).view(shape)
        if self.small == 'one_shot' and stage.numel() * stage.element_size() <= SMALL_REDUCTION_BYTES:
            return torch.ops.symm_mem.one_shot_all_reduce(stage, "sum", self.group.group_name).view(shape)
        self._reduce(stage)
        output = stage.view(shape)
        return output if borrow else output.clone()

    def linear_reduce(self, value, weight):
        # GEMM produces the collective's input in its owned symmetric storage.
        # Row outputs can borrow this storage until the next collective: add-norm
        # consumes it into a separate residual, then QKV/gate-up consumes the
        # normalized value before the next row GEMM overwrites the buffer.
        # Embedding uses all_reduce(), retaining an independent long-lived residual.
        rows = value.reshape(-1, value.shape[-1])
        stage = self.buffer[:rows.shape[0] * weight.shape[0]].view(rows.shape[0], weight.shape[0])
        torch.mm(rows, weight.t(), out=stage)
        return self._finish_reduce(stage, (*value.shape[:-1], weight.shape[0]),
                                   borrow=self.borrow_reduce_output)

    def linear_unreduced(self, value, weight):
        rows = value.reshape(-1, value.shape[-1])
        stage = self.buffer[:rows.shape[0] * weight.shape[0]].view(rows.shape[0], weight.shape[0])
        torch.mm(rows, weight.t(), out=stage)
        return stage.view(*value.shape[:-1], weight.shape[0])

    @contextmanager
    def reduce_norm_scope(self):
        previous = self.linear_reduce
        self.linear_reduce = self.linear_unreduced
        try:
            yield
        finally:
            self.linear_reduce = previous

    @contextmanager
    def prefill_scope(self):
        # Submission is serial on the worker stream. Decode keeps its own policy.
        previous = self.borrow_reduce_output
        self.borrow_reduce_output = previous or self.prefill_borrow_reduce_output
        try:
            yield
        finally:
            self.borrow_reduce_output = previous

    def gather_expert_input(self, value):
        # The local expert kernels consume these rows on the same stream
        # before their output overwrites the reduction buffer.
        stage = self.buffer[:self.world_size * value.numel()].view(-1, value.shape[-1])
        torch.ops.symm_mem.multimem_all_gather_out(value, self.group.group_name, stage)
        return stage

    def scatter_prefill(self, value):
        stage = self.buffer[:value.numel()]
        stage.copy_(value.flatten())
        # Keep the established multimem sum. BF16 reduce_scatter_out rounds
        # differently. Only the owner's slice has to survive buffer reuse.
        self._reduce(stage)
        return stage.view(self.world_size, -1)[self.rank].clone()

    def all_gather(self, value):
        if self.world_size == 1:
            return value.unsqueeze(0)
        shape = (self.world_size, *value.shape)
        # One symmetric byte allocation serves BF16 hidden rows and exact FP32 candidates.
        output = self.gather_buffer.view(value.dtype)[:self.world_size * value.numel()].view(shape)
        if self.multicast_gather:
            torch.ops.symm_mem.multimem_all_gather_out(value, self.group.group_name,
                                                     output.flatten(0, 1))
        else:
            # TP2 without multicast: disjoint rank slices form a sum-gather.
            output.zero_()
            output[self.rank].copy_(value)
            torch.ops.symm_mem.two_shot_all_reduce_(output, "sum", self.group.group_name)
        # Never publish external symmetric storage as a Foundry graph output.
        return output.clone()

    def full_logits(self, value):
        """Diagnostic-only full gather; no vocabulary-sized symmetric allocation."""
        if self.world_size == 1:
            return value.unsqueeze(0)
        local = value.cpu()
        outputs = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(outputs, local, group=self.group)
        return torch.stack(outputs).to(value.device)

    def pointers(self):
        if not self.ready:
            raise RuntimeError("collective not prepared")
        result = {"tp:buffer": self.buffer.data_ptr()}
        if self.world_size == 1:
            return result
        result["tp:multicast"] = self.handle.multicast_ptr
        if self.fastpath:
            result.update({"tp:peer_table": self.handle.buffer_ptrs_dev,
                           "tp:signal_table": self.handle.signal_pad_ptrs_dev})
        if self.gather_buffer is not None:
            result.update({"tp:gather": self.gather_buffer.data_ptr(),
                           "tp:gather_multicast": self.gather_handle.multicast_ptr,
                           "tp:gather_peer_table": self.gather_handle.buffer_ptrs_dev,
                           "tp:gather_signal_table": self.gather_handle.signal_pad_ptrs_dev})
        if self.push is not None:
            result.update(self.push.pointers())
        return result

    def register_resources(self, resources):
        """Retain current-process storage and rendezvous owners for graph leases."""
        if self.reduce_norm is not None:
            self.reduce_norm.register_resources(resources)
        if self.prefill_borrow_reduce_output:
            resources.contract('prefill_row_output', {
                'version':1, 'storage':'tp:buffer', 'phase':'prefill',
                'range':'rows * hidden_size * element_size',
                'producer':'row-gemm-and-inplace-all-reduce',
                'consumers':['residual-add-and-norm', 'next-column-projection-or-lm-head'],
                'content_lifetime':'until-next-collective',
                'completion_domain':'serial-worker-stream',
                'embedding_output':'independent-copy', 'decode_policy':'unchanged'})
        tensors = {'tp:buffer': self.buffer}
        if self.gather_buffer is not None:
            tensors['tp:gather'] = self.gather_buffer
        if self.push is not None:
            tensors.update({'tp:push_storage': self.push.storage,
                            'tp:push_counter': self.push.counter, 'tp:push_table': self.push.table})
        for name, tensor in tensors.items():
            resources.tensor(name, tensor, owner='tp-collective', content='external')
        pointers = {name: address for name, address in self.pointers().items() if name not in tensors}
        # A rendezvous owns remote mappings and device pointer/signal tables.
        # Keep all those owners alive until every graph has relinquished its lease.
        resources.handle('tp:rendezvous', (self.handle, self.gather_handle, self.push, self.group),
                         owner='tp-collective', pointers=pointers)

    def reset_for_restore(self, *, private_prefill=False):
        """Same post-initialization state on SAVE and LOAD; no model collective."""
        if private_prefill:
            torch.cuda.current_stream().synchronize()
            self.stream.synchronize()
        else:
            torch.cuda.synchronize()
        dist.barrier(self.group)
        with torch.cuda.stream(self.stream):
            self.buffer.zero_()
            if self.gather_buffer is not None:
                self.gather_buffer.zero_()
            if self.push is not None:
                self.push.storage.zero_()
                self.push.counter.zero_()
            if self.reduce_norm is not None:
                self.reduce_norm.reset()
        self.stream.synchronize()
        # No rank can start a push while a peer is still clearing its signals.
        dist.barrier(self.group)

    def close(self):
        # Graph owners must have been destroyed and all local work drained first.
        torch.cuda.synchronize()
        self.ready = False
        if self.reduce_norm is not None:
            self.reduce_norm.close()
            self.reduce_norm = None
        if self.push is not None:
            self.push.close()
            self.push = None
        self.handle = None
        self.buffer = None
        self.gather_handle = None
        self.gather_buffer = None
