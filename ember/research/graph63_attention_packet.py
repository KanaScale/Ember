"""Build graph-63's fixed FlashInfer packet from a current first plan.

The caller supplies a prepared, held Framework plan and a mapped activation
arena.  No captured graph parameter bytes enter this adapter.  The returned
packet is a preparation result, not a native graph or replay lease.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

from .graph63_activation_layout import Graph63ActivationArena
from .graph63_first_plan_owner import ProbedGraph63FirstPlan


PACKET_BYTES = 384
PACKER_SHA256 = 'ec4d822195aa54edeeed5794d81db10816ce4b98b605c0c3ba7f663a48cb6742'
ACTIVATION_VIEWS_SHA256 = 'fa2ba7b21125eff9a27265f9182b271e4fe49edb890a54844d02cb9dc60addc2'
FLASHINFER_UTILS_SHA256 = '84a5963f7a2fd0b56fe9c7653165f9764f692090253553e31f099be41f2169fb'


@dataclass(frozen=True)
class Graph63AttentionOffsets:
    layer_id: int
    node_id: int
    merge_node_id: int
    query_offset: int
    output_offset: int
    source_sha256: str


def load_graph63_attention_offsets(data: bytes) -> tuple[Graph63AttentionOffsets, ...]:
    """Consume qualified representative *offsets*, never captured addresses."""
    if (not isinstance(data, bytes) or
            hashlib.sha256(data).hexdigest() != ACTIVATION_VIEWS_SHA256):
        raise ValueError('unqualified graph-63 activation offset source')
    document = json.loads(data)
    if (document.get('version') != 1 or
            document.get('status') != 'representative_offsets_only' or
            document.get('target_rank_materialized') is not False or
            len(document.get('calls', ())) != 193):
        raise ValueError('graph-63 activation offset schema changed')
    rows = []
    for call in document['calls']:
        if call['family'] != 'attention':
            continue
        views = call['views']
        for name, shape, stride in (
                ('query', [1, 2048], [2560, 1]),
                ('output', [1, 2048], [2048, 1])):
            view = views[name]
            if (view['shape'] != shape or view['stride'] != stride or
                    view['dtype'] != 'bfloat16' or
                    view['span_bytes'] != 4096 or
                    type(view['offset']) is not int):
                raise ValueError('graph-63 attention activation ABI changed')
        rows.append(Graph63AttentionOffsets(
            call['layer_id'], call['node_id'], call['merge_node_id'],
            views['query']['offset'], views['output']['offset'],
            ACTIVATION_VIEWS_SHA256))
    if (len(rows) != 64 or {row.layer_id for row in rows} != set(range(64)) or
            len({row.node_id for row in rows}) != 64 or
            len({row.merge_node_id for row in rows}) != 64):
        raise ValueError('incomplete graph-63 attention offsets')
    return tuple(sorted(rows, key=lambda row: row.layer_id))


class Graph63FlashinferInput(C.Structure):
    # Must match experiments/graph63_flashinfer_packet.cuh on the qualified host.
    _fields_ = ([(name, C.c_uint64) for name in (
        'q', 'k', 'v', 'qo_indptr', 'kv_indptr', 'kv_indices',
        'kv_last_page_len', 'o', 'lse', 'int_workspace', 'float_workspace',
        'int_workspace_nbytes', 'float_workspace_nbytes')] +
        [('optional', C.c_uint64 * 8), ('plan', C.c_int64 * 15),
         ('k_strides', C.c_int64 * 4), ('v_strides', C.c_int64 * 4)] +
        [(name, C.c_uint32) for name in (
            'num_qo_heads', 'num_kv_heads', 'page_size', 'head_dim', 'batch_size')] +
        [(name, C.c_int32) for name in (
            'q_stride_n', 'q_stride_h', 'window_left', 'kv_layout')] +
        [(name, C.c_double) for name in (
            'logits_soft_cap', 'sm_scale', 'rope_rcp_scale', 'rope_rcp_theta')] +
        [('token_pos_in_items_len', C.c_int64)])


def _tensor(tensor, *, dtype, shape=None, stride=None):
    if tensor is None or str(tensor.dtype) != 'torch.' + dtype:
        raise ValueError('current FlashInfer tensor dtype changed')
    actual_shape = tuple(int(v) for v in tensor.shape)
    actual_stride = tuple(int(v) for v in tensor.stride())
    if ((shape is not None and actual_shape != tuple(shape)) or
            (stride is not None and actual_stride != tuple(stride)) or
            any(v <= 0 for v in actual_shape) or
            len(actual_shape) != len(actual_stride)):
        raise ValueError('current FlashInfer tensor layout changed')
    storage = tensor.untyped_storage()
    address = tensor.data_ptr()
    base = storage.data_ptr()
    nbytes = storage.nbytes()
    width = {'bfloat16': 2, 'int32': 4, 'uint8': 1, 'float32': 4}[dtype]
    span = width * (1 + sum((count - 1) * step
                            for count, step in zip(actual_shape, actual_stride)))
    if (type(address) is not int or type(base) is not int or
            type(nbytes) is not int or address <= 0 or base <= 0 or
            address < base or address - base + span > nbytes or
            address % width or type(storage._cdata) is not int):
        raise ValueError('current FlashInfer tensor has no live storage')
    return (tensor, address, storage._cdata, nbytes,
            actual_shape, actual_stride, str(tensor.dtype), str(tensor.device))


def _plan(wrapper):
    try:
        plan = tuple(int(value) for value in wrapper._plan_info)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError('current FlashInfer plan unavailable') from error
    if len(plan) != 15:
        raise ValueError('current FlashInfer plan width changed')
    return plan


@dataclass(frozen=True)
class Graph63AlibiOwner:
    held: ProbedGraph63FirstPlan
    utils: object
    device: object
    tensor: object
    snapshot: tuple

    def lookup(self):
        self.require_live()
        return self.tensor

    def require_live(self):
        self.held.require_live()
        current = _tensor(self.tensor, dtype='float32', shape=(16,), stride=(1,))
        if (self.utils._cache_buf.get(('alibi_slopes_16', self.device)) is not self.tensor or
                current[0] is not self.snapshot[0] or
                current[1:] != self.snapshot[1:]):
            raise ValueError('current FlashInfer alibi cache changed')


def prepare_graph63_alibi(held: ProbedGraph63FirstPlan) -> Graph63AlibiOwner:
    """Materialize FlashInfer's exact cached slope tensor outside capture."""
    if not isinstance(held, ProbedGraph63FirstPlan):
        raise ValueError('held first plan required')
    held.require_live()
    if importlib.metadata.version('flashinfer-python') != '0.7.4':
        raise ValueError('unqualified FlashInfer version')
    import torch
    from flashinfer import utils

    if (hashlib.sha256(Path(utils.__file__).read_bytes()).hexdigest()
            != FLASHINFER_UTILS_SHA256):
        raise ValueError('unqualified FlashInfer alibi source')
    device = torch.device(f'cuda:{held.lease.scope.device}')
    if torch.cuda.is_current_stream_capturing():
        raise ValueError('FlashInfer alibi preparation cannot run in CUDA capture')
    tensor = utils._get_cache_alibi_slopes_buf(16, device)
    torch.cuda.synchronize(device)
    owner = Graph63AlibiOwner(
        held, utils, device, tensor,
        _tensor(tensor, dtype='float32', shape=(16,), stride=(1,)))
    owner.require_live()
    return owner


class Graph63PacketLibrary:
    """The host packer built against the exact fixed FlashInfer headers."""

    def __init__(self, path):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != PACKER_SHA256:
            raise ValueError('unqualified graph-63 FlashInfer packer binary')
        self._library = C.CDLL(str(path.resolve()))
        self._pack = self._library.ember_pack_graph63_flashinfer
        self._pack.argtypes = (C.POINTER(Graph63FlashinferInput), C.c_void_p,
                               C.c_size_t)
        self._pack.restype = C.c_int

    def __call__(self, value):
        out = C.create_string_buffer(PACKET_BYTES)
        code = self._pack(C.byref(value), out, PACKET_BYTES)
        if code:
            raise ValueError(f'current FlashInfer packet rejected: {code}')
        return bytes(out)


@dataclass(frozen=True)
class CurrentGraph63AttentionPacket:
    node_id: int
    blob: bytes
    packer: Graph63PacketLibrary
    held: ProbedGraph63FirstPlan
    arena: Graph63ActivationArena
    wrapper: object
    module: object
    backend: object
    layer: object
    alibi_lookup: object
    query_offset: int
    output_offset: int
    plan: tuple[int, ...]
    tensors: tuple[tuple, ...]
    scalars: tuple

    def require_live(self):
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError('invalid current FlashInfer graph node')
        self.held.require_live()
        self.arena.scope.require_same(self.held.lease.scope)
        self.arena.resolve(self.query_offset, 4096)
        self.arena.resolve(self.output_offset, 4096)
        wrappers = self.backend.decode_cuda_graph_metadata.get(1)
        if (self.backend is not self.held.lease.decode_owner.attn_backend or
                self.held.lease.runner.model.model.layers[
                    self.layer.layer_id].self_attn.attn is not self.layer or
                not isinstance(wrappers, list) or len(wrappers) != 1 or
                wrappers[0] is not self.wrapper or
                self.wrapper._cached_module is not self.module or
                _plan(self.wrapper) != self.plan or
                self.alibi_lookup() is not self.tensors[-1][0]):
            raise ValueError('current FlashInfer plan, module or alibi owner changed')
        kv = self.backend.kv_layers.read(self.layer.layer_id).kv()
        if (not isinstance(kv, (tuple, list)) or len(kv) != 2 or
                kv[0] is not self.tensors[0][0] or kv[1] is not self.tensors[1][0]):
            raise ValueError('current FlashInfer KV owner changed')
        current = _current_tensors(self.wrapper, kv, self.alibi_lookup())
        if (len(current) != len(self.tensors) or
                any(a[0] is not b[0] or a[1:] != b[1:]
                    for a, b in zip(current, self.tensors)) or
                _layer_scalars(self.layer, self.wrapper) != self.scalars):
            raise ValueError('current FlashInfer tensor or layer parameters changed')
        if self.packer(_make_input(
                self.tensors, self.plan, self.scalars,
                self.arena.resolve(self.query_offset, 4096),
                self.arena.resolve(self.output_offset, 4096))) != self.blob:
            raise ValueError('current FlashInfer packet bytes changed')


def _current_tensors(wrapper, kv, alibi):
    fields = ('_qo_indptr_buf', '_paged_kv_indptr_buf',
              '_paged_kv_indices_buf', '_paged_kv_last_page_len_buf',
              '_int_workspace_buffer', '_float_workspace_buffer')
    values = (*kv, *(getattr(wrapper, name) for name in fields), alibi)
    dtypes = ('bfloat16', 'bfloat16', 'int32', 'int32', 'int32',
              'int32', 'uint8', 'uint8', 'float32')
    # Workspaces may be uint8 on the fixed fork; their capacity is taken from
    # the tensor view, while storage identity is retained separately.
    return tuple(_tensor(value, dtype=dtype) for value, dtype in zip(values, dtypes))


def _layer_scalars(layer, wrapper):
    if (layer.tp_q_head_num != 16 or layer.head_dim != 128 or
            layer.k_scale_float not in (None, 1) or
            layer.v_scale_float not in (None, 1)):
        raise ValueError('unsupported current graph-63 attention layer')
    result = (float(layer.scaling), float(layer.logit_cap or 0),
              int(wrapper._window_left),
              float(wrapper._rope_scale or 1),
              float(wrapper._rope_theta or 10000))
    if (not all(math.isfinite(x) for x in (result[0], result[1], result[3], result[4]))
            or result[0] <= 0 or result[3] <= 0 or result[4] <= 0):
        raise ValueError('invalid current FlashInfer attention scalar')
    return result


def _make_input(tensors, plan, scalars, q, out):
    x = Graph63FlashinferInput()
    x.q, x.o = q, out
    x.k, x.v = tensors[0][1], tensors[1][1]
    (x.qo_indptr, x.kv_indptr, x.kv_indices, x.kv_last_page_len,
     x.int_workspace, x.float_workspace) = (item[1] for item in tensors[2:8])
    x.int_workspace_nbytes = math.prod(tensors[6][4])
    x.float_workspace_nbytes = math.prod(tensors[7][4])
    x.optional[2] = tensors[8][1]
    x.plan[:] = plan
    x.k_strides[:] = x.v_strides[:] = (256, 256, 128, 1)
    x.num_qo_heads, x.num_kv_heads = 16, 2
    x.page_size, x.head_dim, x.batch_size = 1, 128, 1
    x.q_stride_n, x.q_stride_h = 2048, 128
    x.window_left, x.kv_layout = scalars[2], 0
    x.logits_soft_cap, x.sm_scale = scalars[1], scalars[0]
    x.rope_rcp_scale, x.rope_rcp_theta = 1 / scalars[3], 1 / scalars[4]
    return x


def build_graph63_attention_packet(*, held: ProbedGraph63FirstPlan,
                                   arena: Graph63ActivationArena, layer,
                                   offsets: Graph63AttentionOffsets,
                                   alibi_lookup, packer) -> CurrentGraph63AttentionPacket:
    """Pack one layer after the real no-model-capture first-plan probe.

    The two activation offsets are shared structural inputs. The current rank
    must independently map and hold the VMM arena before this call. The
    Framework supplies a live lookup of FlashInfer's current cached alibi
    tensor; passing a previous rank's tensor is rejected on recheck.
    """
    if (not isinstance(held, ProbedGraph63FirstPlan) or
            not isinstance(arena, Graph63ActivationArena) or
            not isinstance(offsets, Graph63AttentionOffsets) or
            not callable(alibi_lookup) or not callable(packer)):
        raise ValueError('current plan, activation offsets, arena and packer required')
    held.require_live()
    arena.scope.require_same(held.lease.scope)
    if type(getattr(layer, 'layer_id', None)) is not int or not 0 <= layer.layer_id < 64:
        raise ValueError('invalid current graph-63 layer')
    if offsets.layer_id != layer.layer_id:
        raise ValueError('current layer and common attention offsets disagree')
    if offsets.source_sha256 != ACTIVATION_VIEWS_SHA256:
        raise ValueError('unqualified common attention offsets')
    q = arena.resolve(offsets.query_offset, 4096)
    out = arena.resolve(offsets.output_offset, 4096)
    backend = held.lease.decode_owner.attn_backend
    if held.lease.runner.model.model.layers[layer.layer_id].self_attn.attn is not layer:
        raise ValueError('current graph-63 model layer changed')
    wrappers = backend.decode_cuda_graph_metadata.get(1)
    if (not isinstance(wrappers, list) or len(wrappers) != 1 or
            backend.num_wrappers != 1):
        raise ValueError('current graph-63 first-plan wrapper unavailable')
    wrapper = wrappers[0]
    if (wrapper._backend != 'fa2' or wrapper.use_tensor_cores is not True or
            wrapper._kv_layout != 'NHD' or
            not callable(getattr(wrapper._cached_module, 'paged_run', None))):
        raise ValueError('unsupported current FlashInfer JIT specialization')
    kv = backend.kv_layers.read(layer.layer_id).kv()
    if not isinstance(kv, (tuple, list)) or len(kv) != 2:
        raise ValueError('current FlashInfer KV pair missing')
    alibi = alibi_lookup()
    tensors = _current_tensors(wrapper, kv, alibi)
    for item in tensors:
        if item[-1] != f'cuda:{held.lease.scope.device}':
            raise ValueError('current FlashInfer tensor on wrong device')
    for item in tensors[:2]:
        if (len(item[4]) != 3 or item[4][1:] != (2, 128) or
                item[5] != (256, 128, 1)):
            raise ValueError('current graph-63 KV layout changed')
    if tensors[-1][4] != (16,):
        raise ValueError('current alibi buffer layout changed')
    plan = _plan(wrapper)
    scalars = _layer_scalars(layer, wrapper)
    x = _make_input(tensors, plan, scalars, q, out)
    result = CurrentGraph63AttentionPacket(
        offsets.node_id, packer(x), packer, held, arena, wrapper, wrapper._cached_module, backend, layer,
        alibi_lookup, offsets.query_offset, offsets.output_offset,
        plan, tensors, scalars)
    if not isinstance(result.blob, bytes) or len(result.blob) != PACKET_BYTES:
        raise ValueError('current FlashInfer packer returned wrong packet size')
    result.require_live()
    return result
