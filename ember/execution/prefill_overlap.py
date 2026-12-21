"""Private prefill execution storage beside the existing persistent decode graph."""
from contextlib import contextmanager
import torch
import torch.distributed as dist

from ember.resources.resource_runtime import BoundResourceSet, TensorSlotProvider, workspace_scope
from ember.resources.step_resources import StepResources
from ember.distributed.collective import Collective
from ember.resources.blas_workspace import BlasWorkspace, BLAS_BYTES


class PrefillOverlap:
    def __init__(self, model, original, arena, config, bucket, capacity, *, saved=None, record=False):
        self.compute = original.stream
        group = dist.new_group(list(range(config.world_size)), backend='gloo')
        self.collective = Collective(group, original.capacity, original.dtype,
            fastpath=True, prefill_borrow_reduce_output=True,
            pack_gather=original.pack_gather,
            gather_capacity=original.gather_capacity, gather_dtype=original.gather_dtype)
        self.collective.flat_binding = original.flat_binding
        if saved is not None or record:
            self.collective.prepare(saved=saved, record=record)
        else:
            self.collective.prepare()
        self.stream = self.collective.stream
        scratch_pool = getattr(arena, 'scratch', None)
        self.workspace = (scratch_pool.tensor('private') if scratch_pool else
                          torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device='cuda'))
        self.blas = None
        if config.shared_blas_workspace:
            scratch = self.workspace[:BLAS_BYTES]
            if config.memory_isolation == 'blas':
                scratch = torch.empty_like(scratch)
            self.blas = BlasWorkspace(scratch, self.stream)
        self.step = StepResources(bucket, capacity, config.max_context, config.block_size, workspace_scope())
        provider = scratch_pool.provider('prefill') if scratch_pool else TensorSlotProvider('cuda')
        self.arena = BoundResourceSet(arena.plan, workspace_scope(), provider)
        alternatives = {}
        self.tensors = {}
        for name, source in arena.tensors.items():
            storage, offset = self.arena.bind(name)
            first = offset // source.element_size()
            target = storage[first:first + source.numel()].view(source.shape)
            self.tensors[name] = target
            alternatives[(source.data_ptr(), tuple(source.shape))] = target
        # These are ordinary execution attributes, not registered parameters.
        # Capture has already retained the original addresses; only eager prefill
        # sees the private bindings while its CPU forward is being submitted.
        self.bindings = []
        for module, _ in arena.modules:
            source = module.output_buffer
            self.bindings.append((module.__dict__, 'output_buffer', source,
                alternatives[(source.data_ptr(), tuple(source.shape))]))
        for module in (() if getattr(model, 'from_image', False) else model.modules()):
            if module.__dict__.get('collective') is original:
                self.bindings.append((module.__dict__, 'collective', original, self.collective))
        self.ready, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.armed = False
        self.ready.record(self.compute)
        self.done.record(self.stream)
        torch.cuda.synchronize()

    def arm(self):
        # Copies/VMM updates precede this point. Decode can start afterwards;
        # prefill only waits for this earlier boundary, not the decode tail.
        self.ready.record(self.compute)
        self.armed = True

    @contextmanager
    def execution_scope(self):
        if not self.armed:
            self.arm()
        self.stream.wait_event(self.ready)
        for namespace, name, _, private in self.bindings:
            namespace[name] = private
        try:
            with self.collective.prefill_scope():
                yield
        finally:
            for namespace, name, original, _ in self.bindings:
                namespace[name] = original
            self.done.record(self.stream)
            self.compute.wait_event(self.done)
            self.armed = False

    def close(self):
        self.stream.synchronize()
        if self.blas is not None:
            self.blas.close()
        self.step.close()
        self.arena.close()
        self.bindings.clear()
        self.tensors.clear()
        self.workspace = None
        self.collective.close()
