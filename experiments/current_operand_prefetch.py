"""Prepare current tensor views while Framework fills stable weight storage.

The producer creates host tensor descriptors only: no CUDA kernels, plans,
allocations or captures. Activation addresses are provisional until the consumer
validates the materialized arena. Nothing from this queue is executable early.
"""
import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from ember.bindings.gemm_calls import OperatorCall
from ember.research.gemm_binding import require_mapped
from ember.research.graph63_activation_layout import REGION_BASE, REGION_BYTES, LAYOUT_SHA256
from ember.resources.mapped_ranges import MappedRangeIndex


def storage_snapshot(model):
    return tuple((name, tensor, tensor.untyped_storage()._cdata,
                  tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes(),
                  tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype),
                  str(tensor.device)) for name, tensor in model.named_parameters())


def require_same_storage(before, after):
    if len(before) != len(after) or any(
            a[0] != b[0] or a[1] is not b[1] or a[2:] != b[2:]
            for a, b in zip(before, after)):
        raise ValueError('weight storage changed during operand preparation')


@dataclass
class PreparedOperands:
    index: int
    structure_sha: str
    calls: tuple
    borrowed: tuple
    interfaces: tuple
    invocations: tuple
    seconds: float


@dataclass(frozen=True)
class OperandView:
    address: int
    shape: tuple
    stride: tuple
    device: int
    dtype: str


@dataclass(frozen=True)
class TensorSlot:
    index: int


def map_tree(value, leaf_type, resolve):
    if isinstance(value, leaf_type): return resolve(value)
    if isinstance(value, tuple): return tuple(map_tree(v, leaf_type, resolve) for v in value)
    if isinstance(value, list): return [map_tree(v, leaf_type, resolve) for v in value]
    if isinstance(value, dict): return {k: map_tree(v, leaf_type, resolve) for k, v in value.items()}
    return value


def compile_operand_program(operator_source, mapped):
    """Compile address-independent work in the earlier source-loading window."""
    _, recipe, parsed = operator_source
    program = []
    for row, call in zip(recipe['calls'], parsed, strict=True):
        call.validate()
        views = []
        for view in call.views:
            if view.resource == 'graph-arena': require_mapped(view, mapped)
            views.append((view.resource, view.offset, view.shape, view.stride, view.dtype,
                          view.bytes_required))
        invocation = (call.invocation(tuple(TensorSlot(i) for i in range(len(views))))
                      if isinstance(call, OperatorCall) else None)
        program.append((row, call, tuple(views), invocation))
    return tuple(program)


def bind_operand_program(snapshot, resources, rank, resolve_function, device):
    started = time.monotonic()
    calls, borrowed, interfaces, invocations = [], [], [], []
    for row, call, views, tree in snapshot.operand_program:
        operands = []
        for name, offset, shape, stride, dtype, end in views:
            resource = resources.get(name)
            if (resource is None or resource['rank'] != rank
                    or resource['generation'] != 'startup-operands'
                    or resource['nbytes'] < end or resource['address'] <= 0
                    or resource['address'] + resource['nbytes'] > 2**64):
                raise ValueError('missing, stale or insufficient compiled operand resource')
            operands.append(OperandView(resource['address'] + offset, shape, stride, device, dtype))
        operands = tuple(operands)
        calls.append((row, call)); borrowed.append(operands)
        interfaces.append(resolve_function(call) if tree is not None else None)
        invocations.append(map_tree(tree, TensorSlot, lambda slot: operands[slot.index]))
    return PreparedOperands(snapshot.index, snapshot.structure.structural_sha256,
        tuple(calls), tuple(borrowed), tuple(interfaces), tuple(invocations), time.monotonic()-started)


def deferred_view(address, shape, stride, device, dtype):
    return OperandView(address, tuple(shape), tuple(stride), device, dtype)


def materialize_operands(prepared, borrow):
    """Only after current VMM admission; preserve prevalidated invocation trees."""
    started = time.monotonic()
    replacements = {}
    borrowed = []
    for operands in prepared.borrowed:
        tensors = []
        for view in operands:
            tensor = borrow(view.address, list(view.shape), list(view.stride), view.device, view.dtype)
            replacements[id(view)] = tensor
            tensors.append(tensor)
        borrowed.append(tuple(tensors))
    return PreparedOperands(prepared.index, prepared.structure_sha, prepared.calls,
        tuple(borrowed), prepared.interfaces,
        map_tree(prepared.invocations, OperandView, lambda v: replacements[id(v)]),
        prepared.seconds + time.monotonic() - started)


def prepare_operands(snapshot, resources, rank, mapped, borrow, resolve_function, device):
    if getattr(snapshot, 'operand_program', None) is not None:
        return bind_operand_program(snapshot, resources, rank, resolve_function, device)
    started = time.monotonic()
    _, recipe, parsed = snapshot.operator_source
    calls, borrowed, interfaces, invocations = [], [], [], []
    for row, call in zip(recipe['calls'], parsed, strict=True):
        for view in call.views:
            if view.resource == 'graph-arena':
                require_mapped(view, mapped)
        addresses = call.resolve(resources, rank, 'startup-operands')
        operands = tuple(borrow(address, list(view.shape), list(view.stride), device, view.dtype)
                         for address, view in zip(addresses, call.views, strict=True))
        function = resolve_function(call) if isinstance(call, OperatorCall) else None
        invocation = call.invocation(operands) if function is not None else None
        calls.append((row, call)); borrowed.append(operands)
        interfaces.append(function); invocations.append(invocation)
    return PreparedOperands(snapshot.index, snapshot.structure.structural_sha256,
                            tuple(calls), tuple(borrowed), tuple(interfaces),
                            tuple(invocations), time.monotonic() - started)


class OperandPrefetch:
    def __init__(self, model, sources, layout, adapter, torch):
        if hashlib.sha256(layout).hexdigest() != LAYOUT_SHA256:
            raise ValueError('operand preparation requires the qualified layout')
        self.model = model
        self.weights = storage_snapshot(model)
        self.indices = sources.indices
        self.position = 0
        self.ready = False
        self.layout = json.loads(layout)
        mapped = MappedRangeIndex(self.layout['live_ranges'])
        # Rank is only a local descriptor identity until the BindingScope exists.
        self.rank = torch.cuda.current_device()
        self.device = self.rank
        resources = {'graph-arena': dict(address=REGION_BASE, nbytes=REGION_BYTES,
                     rank=self.rank, generation='startup-operands')}
        for name, tensor, _, address, size, _, _, dtype, device in self.weights:
            if dtype != 'torch.bfloat16' or device != f'cuda:{self.device}':
                raise ValueError('operand prefetch requires local BF16 weights')
            resources['weight:' + name] = dict(address=address, nbytes=size,
                rank=self.rank, generation='startup-operands')

        def resolve(call):
            _, name, overload = call.operator.split('.')
            function = getattr(getattr(torch.ops.sglang, name), overload)
            if str(function._schema) != call.schema:
                raise ValueError('current SGLang operator ABI differs from recipe')
            return function

        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ember-operands')
        self.pending = {}
        self.descriptions = {}
        self.started = time.monotonic()
        self.metrics = dict(graphs=0, producer_seconds=0., wait_seconds=0.,
                            weight_count=len(self.weights))
        # Retain futures before the normal source consumer begins popping them.
        for index in self.indices:
            future = sources.pending[index]
            self.descriptions[index] = self.executor.submit(
                lambda f=future: prepare_operands(f.result(), resources, self.rank,
                    mapped, deferred_view, resolve, self.device))
        def materialize(future):
            torch.cuda.set_device(self.device)
            return materialize_operands(future.result(), adapter.borrow_tensor)
        self.materialize = materialize

    def admit(self, model, scope, arena):
        if self.ready or model is not self.model or scope.device != self.device:
            raise ValueError('operand owner/model/device mismatch')
        require_same_storage(self.weights, storage_snapshot(model))
        arena.lease.require_live(scope)
        if (arena.lease.region_base != REGION_BASE or arena.lease.region_nbytes != REGION_BYTES
                or tuple(arena.ranges) != tuple(tuple(p) for p in self.layout['live_ranges'])):
            raise ValueError('prepared operands need the materialized current arena')
        self.scope = scope
        self.arena = arena
        self.ready = True
        self.metrics['framework_lead_seconds'] = time.monotonic() - self.started
        for index, future in self.descriptions.items():
            self.pending[index] = self.executor.submit(self.materialize, future)

    def take(self, index, model, scope, arena, structure):
        if (not self.ready or model is not self.model or scope != self.scope or arena is not self.arena
                or self.position >= len(self.indices) or self.indices[self.position] != index):
            raise ValueError('operand preparation scope/order mismatch')
        arena.lease.require_live(scope)
        started = time.monotonic()
        result = self.pending.pop(index).result()
        self.metrics['wait_seconds'] += time.monotonic() - started
        if result.index != index or result.structure_sha != structure.structural_sha256:
            raise ValueError('prepared operand graph identity changed')
        self.position += 1
        self.descriptions.pop(index, None)
        self.metrics['graphs'] += 1
        self.metrics['producer_seconds'] += result.seconds
        return result

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
        self.descriptions.clear()


_pending = None


def start_current_operand_preparation(model):
    global _pending
    if os.environ.get('EMBER_CURRENT_OPERAND_PREFETCH') != '1':
        return
    from experiments.current_source_prefetch import _early
    if _pending is not None or _early is None or _early.ahead != len(_early.indices):
        raise ValueError('operand prefetch requires owned early sources')
    import torch
    sys.path.insert(0, os.environ['EMBER_GRAPH63_ADAPTER_DIR'])
    import ember_gemm_resource_view as adapter
    _pending = OperandPrefetch(model, _early,
        Path(os.environ['EMBER_GRAPH63_SHARED_LAYOUT']).read_bytes(), adapter, torch)


def admit_current_operand_preparation(model, scope, arena):
    if os.environ.get('EMBER_CURRENT_OPERAND_PREFETCH') != '1':
        return None
    if _pending is None:
        raise ValueError('operand prefetch needs the Framework loader hook')
    _pending.admit(model, scope, arena)
    return _pending


def current_prepared_operands(index, model, scope, arena, structure):
    if os.environ.get('EMBER_CURRENT_OPERAND_PREFETCH') != '1':
        return None
    if _pending is None:
        raise ValueError('missing operand preparation owner')
    return _pending.take(index, model, scope, arena, structure)


def close_current_operand_preparation():
    global _pending
    if _pending is not None:
        _pending.close()
        _pending = None


atexit.register(close_current_operand_preparation)
