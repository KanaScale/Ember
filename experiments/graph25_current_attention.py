"""Held current FlashInfer calls; complete ABI comes from wrapper.run lowering."""
from dataclasses import dataclass
import hashlib
import json

from ember.research.graph63_attention_packet import _current_tensors, _layer_scalars, _plan
from ember.bindings.owner_validation import shared_owner_check


@dataclass
class CurrentAttentionCall:
    node_id: int
    query_offset: int
    output_offset: int
    held: object
    arena: object
    backend: object
    wrapper: object
    layer: object
    alibi: object
    plan: tuple
    tensors: tuple
    scalars: tuple
    batch_size: int = 39
    blob: object = None

    @property
    def scope(self):
        return self.arena.scope

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        self.held.require_live()
        self.arena.lease.require_live(self.arena.scope)
        self.arena.scope.require_same(self.held.lease.scope)
        if (self.backend is not self.held.lease.decode_owner.attn_backend
                or self.backend.decode_cuda_graph_metadata[self.batch_size] != [self.wrapper]
                or self.held.lease.runner.model.model.layers[
                    self.layer.layer_id].self_attn.attn is not self.layer
                or _plan(self.wrapper) != self.plan
                or _layer_scalars(self.layer, self.wrapper) != self.scalars):
            raise ValueError('current batch39 attention owner changed')
        current = _current_tensors(self.wrapper,
            self.backend.kv_layers.read(self.layer.layer_id).kv(), self.alibi.lookup())
        if any(a[0] is not b[0] or a[1:] != b[1:]
               for a, b in zip(current, self.tensors)):
            raise ValueError('current batch39 attention storage changed')


def prepare_calls(held, arena, path, alibi, graph_index=25):
    batch_size = 64 - graph_index
    from experiments.current_graph_sources import read_source
    data = read_source(graph_index, path)
    from experiments.current_graph_sources import qualification, verify_source
    if qualification(graph_index):
        verify_source(graph_index, path)
    else:
        if hashlib.sha256(data).hexdigest() != {25: '6e0acf1f431f7cc1a174bb2ffd8127dbb0581dddd9e9980d759d83f5e8a10949', 0: '132b0e6a385365056452e667be9502ce642b9a00b4bfb8c46eec4f0719d51863'}[graph_index]:
            raise ValueError('unqualified batch39 attention offsets')
    rows = json.loads(data)['calls']
    if len(rows) != 64 or [r['layer_id'] for r in rows] != list(range(64)):
        raise ValueError('incomplete batch39 attention mapping')
    if __import__('os').environ.get('EMBER_ATTENTION_RESOURCE_BATCH') == '1':
        from experiments.current_attention_resources import prepare_attention_batch
        return prepare_attention_batch(held, arena, rows, alibi, batch_size)
    backend = held.lease.decode_owner.attn_backend
    wrapper, = backend.decode_cuda_graph_metadata[batch_size]
    calls = []
    for row in rows:
        layer = held.lease.runner.model.model.layers[row['layer_id']].self_attn.attn
        call = CurrentAttentionCall(row['node_id'], row['query_offset'], row['output_offset'],
            held, arena, backend, wrapper, layer, alibi, _plan(wrapper),
            _current_tensors(wrapper, backend.kv_layers.read(layer.layer_id).kv(), alibi.lookup()),
            _layer_scalars(layer, wrapper), batch_size)
        call.require_live()
        calls.append(call)
    return tuple(calls)
