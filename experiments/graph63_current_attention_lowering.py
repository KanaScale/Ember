"""Lower current graph-63 FlashInfer attention/merge calls without model capture.

The operator and its plan belong to the current rank.  The representative
recipe supplies only layer/node identity and the two activation offsets.
"""
from __future__ import annotations
from ember.bindings.owner_validation import shared_owner_check

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.representative_graph_source import RepresentativeGraphStructure


@dataclass
class CurrentAttentionCapture:
    scope: object
    graph: object
    stream: object
    borrowed: tuple
    packets: tuple
    records: tuple[dict, ...]
    seconds: float
    graph_handle: int

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        if int(self.graph.raw_cuda_graph()) != self.graph_handle:
            raise ValueError('current attention capture graph changed')
        if len(self.records) != 128:
            raise ValueError('current attention/merge node coverage changed')
        checked_batches = set()
        for packet in self.packets:
            resources = getattr(packet, 'resources', None)
            if resources is None:
                packet.require_live()
            elif id(resources) not in checked_batches:
                resources.require_live()
                checked_batches.add(id(resources))


def attention_merge_pairs(recipe_bytes: bytes,
                          graph_index: int = 63) -> tuple[tuple[int, int, int], ...]:
    recipe = json.loads(recipe_bytes)
    if (graph_index not in range(64) or recipe.get('version') != 1
            or recipe.get('graph_index') != graph_index
            or recipe.get('status') != 'representative_semantic_recipes'):
        raise ValueError('unqualified attention/merge recipe')
    by_layer = defaultdict(dict)
    for row in recipe['calls']:
        if row['family'] in ('attention', 'merge'):
            layer = row.get('call_metadata', {}).get('layer_id')
            if (type(layer) is not int or not 0 <= layer < 64
                    or row['family'] in by_layer[layer]):
                raise ValueError('duplicate or invalid attention/merge layer')
            by_layer[layer][row['family']] = row['node_id']
    if (set(by_layer) != set(range(64))
            or any(set(pair) != {'attention', 'merge'} for pair in by_layer.values())):
        raise ValueError('incomplete attention/merge layer mapping')
    return tuple((layer, by_layer[layer]['attention'], by_layer[layer]['merge'])
                 for layer in range(64))


def lower_graph63_attention(runner, *, packets, recipe_path: Path,
                            arena, adapter, ops,
                            structure: RepresentativeGraphStructure,
                            graph_index: int = 63) -> CurrentAttentionCapture:
    import torch
    from foundry.integration.sglang import runtime

    from experiments.current_graph_sources import qualification, verify_source
    qualified_source = qualification(graph_index)
    if qualified_source: verify_source(graph_index, recipe_path)
    from experiments.current_graph_sources import read_source
    pairs = attention_merge_pairs(read_source(graph_index, recipe_path), graph_index)
    packets = tuple(packets)
    batch_size = 64 - graph_index
    if (len(packets) != 64 or not isinstance(structure, RepresentativeGraphStructure)
            or len(structure.nodes) != (qualified_source['nodes'] if qualified_source else {63: 1095, 62: 1159, 56: 1223, 25: 1095, 0: 1098}[graph_index])):
        raise ValueError('incomplete current graph-63 attention source')
    by_node = {node.id: node for node in structure.nodes}
    borrowed = []
    layer_calls = []
    for layer_id, attention_node, merge_node in pairs:
        packet = packets[layer_id]
        packet.require_live()
        if packet.node_id != attention_node:
            raise ValueError('current attention packet/node mapping changed')
        layer = runner.model.model.layers[layer_id].self_attn.attn
        wrapper = packet.wrapper
        if (layer is not packet.layer or wrapper is not packet.wrapper
                or wrapper._backend != 'fa2' or wrapper.use_tensor_cores is not True):
            raise ValueError('current FlashInfer owner or specialization changed')
        q = adapter.borrow_tensor(arena.resolve(packet.query_offset, 4096 * batch_size),
                                  [batch_size, 16, 128], [2048, 128, 1],
                                  torch.cuda.current_device(), 'bfloat16')
        out = adapter.borrow_tensor(arena.resolve(packet.output_offset, 4096 * batch_size),
                                    [batch_size, 16, 128], [2048, 128, 1],
                                    torch.cuda.current_device(), 'bfloat16')
        kv = packet.backend.kv_layers.read(layer_id).kv()
        borrowed.append((q, out, kv))
        layer_calls.append((wrapper, q, kv, out, layer, attention_node, merge_node))
    with runtime.allocation_region_suspended():
        if graph_index != 63 or qualified_source is not None:
            if any(call[4].scaling != layer_calls[0][4].scaling
                   or call[4].logit_cap != layer_calls[0][4].logit_cap
                   for call in layer_calls):
                raise ValueError('batch-2 attention layers use distinct scalar state')
            layer_calls[0][0]._sm_scale = layer_calls[0][4].scaling
            layer_calls[0][0]._logits_soft_cap = layer_calls[0][4].logit_cap
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.cuda.graph(graph, stream=stream):
            for wrapper, q, kv, out, layer, _, _ in layer_calls:
                wrapper.run(q, kv, out=out, k_scale=layer.k_scale_float,
                            v_scale=layer.v_scale_float)
        torch.cuda.synchronize()
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != 128:
        raise ValueError(f'current FlashInfer emitted {len(ordered)} nodes, expected 128')
    binaries = {}
    records = []
    for (layer_id, attention_node, merge_node), handles in zip(
            pairs, zip(ordered[::2], ordered[1::2])):
        for family, node_id, handle in (('attention', attention_node, handles[0]),
                                        ('merge', merge_node, handles[1])):
            record = dict(adapter.kernel_record(int(handle)))
            original = by_node[node_id]
            if (original.kind != 0
                    or tuple(record.get('geometry', ())) != original.launch
                    or tuple(record.get('function_attributes', ()))
                    != original.function_attributes):
                raise ValueError(f'current {family} launch/attributes differ at node {node_id}')
            key = (record['binary_handle'], record['library_kernel'])
            if key not in binaries:
                from ember.bindings.current_binary_catalog import copy_current_binary
                crc64, binary = copy_current_binary(ops, *key, scope=arena.scope, capture=graph)
                binaries[key] = (identify_current_binary(
                    binary, expected_foundry_crc64=crc64), binary)
            identity, binary = binaries[key]
            record.update(node_id=node_id, native_node_handle=int(handle),
                          layer_id=layer_id, family=family,
                          binary_hash=identity.foundry_crc64,
                          binary_sha256=identity.sha256, binary_bytes=binary)
            if family == 'attention':
                args = record.get('arguments', ())
                record['packet_matches_live'] = None if packets[layer_id].blob is None else (
                    len(args) == 1 and args[0].get('size') == 384
                    and args[0].get('bytes') == packets[layer_id].blob)
            records.append(record)
    result = CurrentAttentionCapture(arena.scope, graph, stream, tuple(borrowed),
                                     packets, tuple(records), time.monotonic() - started,
                                     int(graph.raw_cuda_graph()))
    result.require_live()
    return result


def summary(capture: CurrentAttentionCapture) -> dict:
    capture.require_live()
    return dict(nodes=len(capture.records), seconds=capture.seconds,
                attention=64, merge=64,
                packet_matches_live=sum(r['packet_matches_live'] is True for r in capture.records
                                        if r['family'] == 'attention'),
                binaries=sorted({r['binary_sha256'] for r in capture.records}),
                node_ids_sha256=hashlib.sha256(json.dumps(
                    [r['node_id'] for r in capture.records]).encode()).hexdigest())
