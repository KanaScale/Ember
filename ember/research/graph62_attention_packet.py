"""Current-rank batch-2 FlashInfer packet from a held Framework plan.

The representative source supplies VMM offsets only. In batch 2, FlashInfer
reads the contiguous destination of the graph's direct-copy Q kernel.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .graph63_attention_packet import (
    PACKET_BYTES, Graph63FlashinferInput, _current_tensors, _layer_scalars,
    _make_input, _plan,
)

OFFSETS_SHA256 = '66cedaae10abcfab56a9c8e0a4f211bdced03a8e02205218b2073628a2bd1ac1'
PACKER_SHA256 = '7431a81e7397dbca8555cc345e295ec680b927a27ee98b44bb47f95f10eb3320'
OFFSETS56_SHA256 = 'aba19153b4800f2ed4b0dc0affdd90624938663a9594167159bba627cda088a0'
PACKER56_SHA256 = '0850003bc0e963fa95ca051c347948f4cd3f96c2cdaf714d8f09ea404f1bc74b'


def load_graph62_attention_offsets(data: bytes,
                                   graph_index: int = 62) -> tuple[dict, ...]:
    expected_sha = {62: OFFSETS_SHA256, 56: OFFSETS56_SHA256}.get(graph_index)
    if expected_sha is None or hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError('unqualified graph-62 attention offset source')
    document = json.loads(data)
    rows = document.get('calls')
    batch_size = 64 - graph_index
    if (document.get('version') != 1 or document.get('graph_index') != graph_index
            or document.get('batch_size') != batch_size
            or document.get('status') != 'representative_offsets_only'
            or document.get('target_rank_materialized') is not False
            or not isinstance(rows, list) or len(rows) != 64
            or [row.get('layer_id') for row in rows] != list(range(64))):
        raise ValueError('graph-62 attention offset schema changed')
    for row in rows:
        if (row.get('query_span_bytes') != 4096 * batch_size
                or row.get('output_span_bytes') != 4096 * batch_size
                or any(type(row.get(key)) is not int or row[key] < 0 for key in
                       ('node_id', 'merge_node_id', 'source_query_offset',
                        'query_offset', 'output_offset'))):
            raise ValueError('graph-62 attention offset roles changed')
    return tuple(rows)


class Graph62PacketLibrary:
    def __init__(self, path, graph_index: int = 62):
        path = Path(path)
        expected_sha = {62: PACKER_SHA256, 56: PACKER56_SHA256}.get(graph_index)
        if expected_sha is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError('unqualified graph-62 FlashInfer packer binary')
        self.graph_index = graph_index
        self._library = C.CDLL(str(path.resolve()))
        self._pack = self._library.ember_pack_graph63_flashinfer
        self._pack.argtypes = (C.POINTER(Graph63FlashinferInput), C.c_void_p, C.c_size_t)
        self._pack.restype = C.c_int

    def __call__(self, value):
        out = C.create_string_buffer(PACKET_BYTES)
        code = self._pack(C.byref(value), out, PACKET_BYTES)
        if code:
            raise ValueError(f'current batch-2 FlashInfer packet rejected: {code}')
        return bytes(out)


@dataclass(frozen=True)
class CurrentGraph62AttentionPacket:
    node_id: int
    blob: bytes
    held: object
    arena: object
    wrapper: object
    backend: object
    layer: object
    alibi_lookup: object
    packer: Graph62PacketLibrary
    offsets: dict
    plan: tuple
    tensors: tuple
    scalars: tuple
    batch_size: int = 2

    @property
    def query_offset(self):
        return self.offsets['query_offset']

    @property
    def output_offset(self):
        return self.offsets['output_offset']

    def require_live(self):
        self.held.require_live()
        self.arena.scope.require_same(self.held.lease.scope)
        if (self.node_id != self.offsets['node_id']
                or self.backend is not self.held.lease.decode_owner.attn_backend
                or self.held.lease.runner.model.model.layers[
                    self.layer.layer_id].self_attn.attn is not self.layer
                or self.backend.decode_cuda_graph_metadata.get(self.batch_size) != [self.wrapper]
                or _plan(self.wrapper) != self.plan
                or self.alibi_lookup() is not self.tensors[-1][0]):
            raise ValueError('current batch-2 attention owner changed')
        kv = self.backend.kv_layers.read(self.layer.layer_id).kv()
        current = _current_tensors(self.wrapper, kv, self.alibi_lookup())
        if (len(current) != len(self.tensors)
                or any(a[0] is not b[0] or a[1:] != b[1:]
                       for a, b in zip(current, self.tensors))
                or _layer_scalars(self.layer, self.wrapper) != self.scalars):
            raise ValueError('current batch-2 attention tensor changed')
        q = self.arena.resolve(self.query_offset, 4096 * self.batch_size)
        out = self.arena.resolve(self.output_offset, 4096 * self.batch_size)
        x = _make_input(self.tensors, self.plan, self.scalars, q, out)
        x.batch_size = self.batch_size
        if self.packer(x) != self.blob:
            raise ValueError('current batch-2 attention packet changed')


def build_graph62_attention_packets(*, held, arena, offsets, alibi_lookup,
                                    packer, graph_index: int = 62):
    held.require_live()
    if graph_index not in (62, 56) or packer.graph_index != graph_index:
        raise ValueError('batch attention graph/packer identity mismatch')
    batch_size = 64 - graph_index
    arena.scope.require_same(held.lease.scope)
    backend = held.lease.decode_owner.attn_backend
    wrappers = backend.decode_cuda_graph_metadata.get(batch_size)
    if not isinstance(wrappers, list) or len(wrappers) != 1:
        raise ValueError('current batch-2 FlashInfer wrapper unavailable')
    wrapper = wrappers[0]
    if (wrapper._backend != 'fa2' or wrapper.use_tensor_cores is not True
            or wrapper._kv_layout != 'NHD'
            or not callable(getattr(wrapper._cached_module, 'paged_run', None))):
        raise ValueError('current batch-2 FlashInfer specialization changed')
    plan = _plan(wrapper)
    result = []
    for row in offsets:
        layer = held.lease.runner.model.model.layers[row['layer_id']].self_attn.attn
        kv = backend.kv_layers.read(layer.layer_id).kv()
        tensors = _current_tensors(wrapper, kv, alibi_lookup())
        if any(tensor[-1] != f'cuda:{held.lease.scope.device}' for tensor in tensors):
            raise ValueError('current batch-2 FlashInfer tensor on wrong device')
        scalars = _layer_scalars(layer, wrapper)
        q = arena.resolve(row['query_offset'], 4096 * batch_size)
        out = arena.resolve(row['output_offset'], 4096 * batch_size)
        x = _make_input(tensors, plan, scalars, q, out)
        x.batch_size = batch_size
        packet = CurrentGraph62AttentionPacket(
            row['node_id'], packer(x), held, arena, wrapper, backend,
            layer, alibi_lookup, packer, row, plan, tensors, scalars,
            batch_size=batch_size)
        packet.require_live()
        result.append(packet)
    return tuple(result)
