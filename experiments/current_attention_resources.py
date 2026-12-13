"""Framework-owned per-graph attention resources, shared by all layer calls.

Snapshots describe current objects only. They do not contain old kernel bytes
and are never reused across plan generations. Runtime retains the batch via
each call until its constructed graph is released.
"""
from dataclasses import dataclass

from ember.research.graph63_attention_packet import _tensor, _plan, _layer_scalars
from ember.bindings.owner_validation import shared_owner_check


_FIELDS = ('_qo_indptr_buf', '_paged_kv_indptr_buf', '_paged_kv_indices_buf',
           '_paged_kv_last_page_len_buf', '_int_workspace_buffer',
           '_float_workspace_buffer')
_DTYPES = ('int32', 'int32', 'int32', 'int32', 'uint8', 'uint8')


def _common_tensors(wrapper, alibi):
    return tuple(_tensor(getattr(wrapper, name), dtype=dtype)
                 for name, dtype in zip(_FIELDS, _DTYPES)) + (
                     _tensor(alibi, dtype='float32'),)


def _kv_tensors(kv):
    if len(kv) != 2:
        raise ValueError('attention KV pair changed')
    return tuple(_tensor(tensor, dtype='bfloat16') for tensor in kv)


def _same(current, expected):
    return (len(current) == len(expected) and
            all(a[0] is b[0] and a[1:] == b[1:]
                for a, b in zip(current, expected)))


@dataclass(frozen=True)
class AttentionLayerResources:
    layer: object
    kv: tuple
    scalars: tuple


@dataclass(frozen=True)
class AttentionResourceBatch:
    held: object
    arena: object
    backend: object
    wrapper: object
    module: object
    alibi: object
    plan: tuple
    common_tensors: tuple
    layers: tuple
    batch_size: int

    @property
    def scope(self):
        return self.arena.scope

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        self.held.require_live()
        self.arena.lease.require_live(self.scope)
        self.scope.require_same(self.held.lease.scope)
        if (self.backend is not self.held.lease.decode_owner.attn_backend or
                self.backend.decode_cuda_graph_metadata[self.batch_size] != [self.wrapper] or
                self.wrapper._cached_module is not self.module or
                _plan(self.wrapper) != self.plan or
                self.wrapper._backend != 'fa2' or self.wrapper.use_tensor_cores is not True):
            raise ValueError('attention batch plan or owner changed')
        if not _same(_common_tensors(self.wrapper, self.alibi.lookup()), self.common_tensors):
            raise ValueError('attention batch shared storage changed')
        layers = self.held.lease.runner.model.model.layers
        if len(layers) != len(self.layers):
            raise ValueError('attention model layer count changed')
        for index, entry in enumerate(self.layers):
            if (layers[index].self_attn.attn is not entry.layer or
                    entry.layer.layer_id != index or
                    _layer_scalars(entry.layer, self.wrapper) != entry.scalars):
                raise ValueError('attention layer owner or scalars changed')
            kv = self.backend.kv_layers.read(index).kv()
            if not _same(_kv_tensors(kv), entry.kv):
                raise ValueError('attention layer KV storage changed')


@dataclass(frozen=True)
class BatchedAttentionCall:
    node_id: int
    query_offset: int
    output_offset: int
    resources: AttentionResourceBatch
    entry: AttentionLayerResources
    blob: object = None

    @property
    def scope(self): return self.resources.scope

    @property
    def wrapper(self): return self.resources.wrapper

    @property
    def layer(self): return self.entry.layer

    @property
    def backend(self): return self.resources.backend

    def require_live(self, scope=None):
        self.resources.require_live(scope)


def prepare_attention_batch(held, arena, rows, alibi, batch_size):
    """Export one common snapshot plus the explicitly distinct per-layer KV."""
    if (not 1 <= batch_size <= 64 or len(rows) != 64 or
            [r['layer_id'] for r in rows] != list(range(64))):
        raise ValueError('incomplete attention batch source')
    held.require_live()
    arena.scope.require_same(held.lease.scope)
    arena.lease.require_live(arena.scope)
    backend = held.lease.decode_owner.attn_backend
    wrapper, = backend.decode_cuda_graph_metadata[batch_size]
    layers = held.lease.runner.model.model.layers
    entries = tuple(AttentionLayerResources(
        layers[index].self_attn.attn,
        _kv_tensors(backend.kv_layers.read(index).kv()),
        _layer_scalars(layers[index].self_attn.attn, wrapper)) for index in range(64))
    resources = AttentionResourceBatch(held, arena, backend, wrapper,
        wrapper._cached_module, alibi, _plan(wrapper),
        _common_tensors(wrapper, alibi.lookup()), entries, batch_size)
    resources.require_live()
    return tuple(BatchedAttentionCall(row['node_id'], row['query_offset'],
        row['output_offset'], resources, entry) for row, entry in zip(rows, entries))
