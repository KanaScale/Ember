"""Lower graph-63's three non-push tail kernels from current Framework owners.

The representative source supplies only node identity and activation offsets.
The CUDA subgraph contains one embedding, one symmetric gather and one logits
cast/softcap call; it never invokes a complete model forward.
"""
from __future__ import annotations
from ember.bindings.owner_validation import shared_owner_check

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.representative_graph_source import RepresentativeGraphStructure

TAIL_OFFSETS_SHA62 = 'e5dc0689001130cbd057b8aa8e17f5b8572696c76a128381c48a3153392a06f6'
GRAPH62_SHA256 = '4b9ada287475f0e3d7ff0963a2443615c2989f4d5abb1f2a64f3fb8e60985e0c'
TAIL_OFFSETS_SHA56 = '9e47bccd0fb6185a1d612495ddfefbfd5bdb9abcb58d4923e2066991d2c90eb5'
GRAPH56_SHA256 = 'da14b525e9ea6fe416d7ce4546f5461b6a86cf455ac1c0cd457767527405eed5'


@dataclass
class CurrentTailCapture:
    scope: object
    arena: object
    graph: object
    stream: object
    borrowed: tuple
    owners: tuple
    records: tuple[dict, ...]
    seconds: float
    graph_handle: int

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        self.arena.lease.require_live(self.scope)
        if int(self.graph.raw_cuda_graph()) != self.graph_handle:
            raise ValueError('current tail capture graph changed')
        if len(self.records) != 3 or {row['family'] for row in self.records} != {
                'embedding', 'all_gather', 'softcap'}:
            raise ValueError('incomplete current graph-63 tail capture')
        embedding, weight, address, storage, gatherer, state = self.owners
        if (embedding.weight is not weight or weight.data_ptr() != address
                or weight.untyped_storage()._cdata != storage
                or gatherer._state is not state):
            raise ValueError('current graph-63 tail owner changed')


def lower_graph63_tail(runner, *, source_path: Path, arena, adapter, ops,
                       structure: RepresentativeGraphStructure,
                       graph_index: int = 63) -> CurrentTailCapture:
    import torch
    import torch.distributed as dist
    import triton
    from foundry.integration.sglang import runtime
    from sglang.kernels.ops.activation.softcap import (
        cast_to_float32_logits, softcap_to_float32_logits,
    )
    from sglang.kernels.ops.embeddings.vocab_parallel_embedding import (
        _vocab_parallel_embedding_kernel,
    )
    from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
        MultimemAllGatherState, all_gather_inner,
    )

    from experiments.current_graph_sources import read_source
    source_bytes = read_source(graph_index, source_path)
    from experiments.current_graph_sources import qualification, verify_source
    q = qualification(graph_index)
    if q: verify_source(graph_index, source_path)
    expected_offsets = {62: TAIL_OFFSETS_SHA62,
                        56: TAIL_OFFSETS_SHA56, 25: 'f3246aeaac07fefc2478a816b34e8081a2dcc11a8ac660cc7bb2501b737d4665', 0: '4db6ea8fae66687bc09f948ab36798cc199a5d9c4d0e2e66fd29a512020f7b49'}.get(graph_index)
    if q: expected_offsets = q['files'][Path(source_path).name]
    if (not q and graph_index not in (63, 62, 56, 25, 0)) or (expected_offsets is not None and
            hashlib.sha256(source_bytes).hexdigest() != expected_offsets):
        raise ValueError('unqualified current tail offset source')
    source = json.loads(source_bytes)
    if (source.get('version') != 1
            or source.get('status') != 'representative_pointer_offsets_only'
            or source.get('graph_index') != graph_index
            or not isinstance(structure, RepresentativeGraphStructure)
            or structure.source_sha256 != source.get('representative_sha256')
            or (not q and graph_index == 62 and structure.source_sha256 != GRAPH62_SHA256)
            or (not q and graph_index == 56 and structure.source_sha256 != GRAPH56_SHA256)
            or source.get('layout_sha256') is None):
        raise ValueError('unqualified current graph-63 tail source')
    rows = {row['family']: row for row in source['calls']
            if row['family'] != 'push'}
    if set(rows) != {'embedding', 'all_gather', 'softcap'}:
        raise ValueError('incomplete non-push tail source')
    by_node = {node.id: node for node in structure.nodes}
    if any(by_node[row['node_id']].kind != 0 for row in rows.values()):
        raise ValueError('tail node is not a kernel')

    embedding = runner.model.model.embed_tokens
    shard = embedding.shard_indices
    weight = embedding.weight
    if (tuple(weight.shape) != (37984, 5120)
            or weight.dtype != torch.bfloat16):
        raise ValueError('current embedding weight layout changed')
    batch_size = 64 - graph_index
    ids = runner.graph63_static_decode_runner.buffers.input_ids[:batch_size]
    embedding_out = adapter.borrow_tensor(
        arena.resolve(rows['embedding']['output_offset'], 10240 * batch_size),
        [batch_size, 5120], [5120, 1], torch.cuda.current_device(), 'bfloat16')
    gather_in = adapter.borrow_tensor(
        arena.resolve(rows['all_gather']['input_offset'], 75968 * batch_size),
        [batch_size, 37984], [37984, 1], torch.cuda.current_device(), 'bfloat16')
    # This output predates the graph activation span. Its current owner is the
    # Framework's shared logits buffer, not the graph activation arena.
    logits_out = runner.graph63_static_decode_runner.buffers.next_token_logits_buffer[:batch_size]
    if (tuple(logits_out.shape) != (batch_size, 151936)
            or tuple(logits_out.stride()) != (151936, 1)
            or logits_out.dtype != torch.float32):
        raise ValueError('current graph-63 logits output view changed')
    processor = runner.model.logits_processor
    gatherer = processor._logits_gatherer
    state = gatherer._state
    if (not isinstance(state, MultimemAllGatherState)
            or state.world_size != 4 or state.hidden_dim != 151936):
        raise ValueError('current symmetric logits gather state changed')
    dist.barrier(group=state.group)
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.cuda.graph(graph, stream=stream):
            _vocab_parallel_embedding_kernel[(batch_size, triton.cdiv(5120, 1024))](
                ids, weight, embedding_out, 5120, weight.stride(0),
                shard.org_vocab_start_index, shard.org_vocab_end_index,
                shard.num_org_vocab_padding, shard.added_vocab_start_index,
                shard.added_vocab_end_index, BLOCK_H=1024, num_warps=8)
            gathered = all_gather_inner(
                state, gather_in, tp_hidden_dim=151936,
                skip_entry_sync=gatherer._skip_entry_sync, safe=False)
            if processor.final_logit_softcapping is None:
                cast_to_float32_logits(gathered, logits_out)
            else:
                softcap_to_float32_logits(
                    gathered, processor.final_logit_softcapping, logits_out)
        torch.cuda.synchronize()
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != 3:
        raise ValueError(f'current tail emitted {len(ordered)} nodes, expected 3')
    binaries = {}
    records = []
    for family, handle in zip(('embedding', 'all_gather', 'softcap'), ordered):
        node_id = rows[family]['node_id']
        record = dict(adapter.kernel_record(int(handle)))
        original = by_node[node_id]
        if (tuple(record.get('geometry', ())) != original.launch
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
                      family=family, binary_hash=identity.foundry_crc64,
                      binary_sha256=identity.sha256, binary_bytes=binary)
        records.append(record)
    result = CurrentTailCapture(
        arena.scope, arena, graph, stream,
        (ids, embedding_out, gather_in, logits_out, gathered),
        (embedding, weight, weight.data_ptr(), weight.untyped_storage()._cdata,
         gatherer, state),
        tuple(records), time.monotonic() - started,
        int(graph.raw_cuda_graph()))
    result.require_live()
    return result


def summary(capture: CurrentTailCapture) -> dict:
    capture.require_live()
    return dict(nodes=len(capture.records), seconds=capture.seconds,
                node_ids_sha256=hashlib.sha256(json.dumps(
                    [r['node_id'] for r in capture.records]).encode()).hexdigest(),
                binaries=sorted({r['binary_sha256'] for r in capture.records}))
