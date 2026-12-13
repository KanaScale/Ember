"""Compare batch-2 current-rank FlashInfer packets with current local calls."""
from __future__ import annotations

import hashlib
import struct

from ember.research.graph62_attention_packet import (
    Graph62PacketLibrary, build_graph62_attention_packets,
    load_graph62_attention_offsets,
)
from ember.research.graph63_attention_packet import prepare_graph63_alibi


def probe_batch2_attention(runner, held, arena, adapter, structure, *,
                           offsets_path, library_path):
    import torch
    from foundry.integration.sglang import runtime

    offsets_bytes = offsets_path.read_bytes()
    offsets = load_graph62_attention_offsets(offsets_bytes)
    packer = Graph62PacketLibrary(library_path)
    alibi = prepare_graph63_alibi(held)
    packets = build_graph62_attention_packets(
        held=held, arena=arena, offsets=offsets,
        alibi_lookup=alibi.lookup, packer=packer)
    if len(packets) != 64 or len({id(p.wrapper) for p in packets}) != 1:
        raise ValueError('batch-2 FlashInfer current packets incomplete')
    wrapper = packets[0].wrapper
    # FlashInfer's legacy forward() sets these Python fields before run().
    # Supplying out= requires run(); mirror the actual Framework forward fields.
    if any(p.layer.scaling != packets[0].layer.scaling
           or p.layer.logit_cap != packets[0].layer.logit_cap for p in packets):
        raise ValueError('batch-2 layers require distinct FlashInfer scalar state')
    wrapper._sm_scale = packets[0].layer.scaling
    wrapper._logits_soft_cap = packets[0].layer.logit_cap
    wrapper._qo_indptr_buf[:3].copy_(torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32))
    wrapper._paged_kv_indptr_buf[:3].copy_(torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32))
    wrapper._paged_kv_indices_buf[:2].zero_()
    wrapper._paged_kv_last_page_len_buf[:2].fill_(1)
    borrowed, calls = [], []
    for packet in packets:
        q = adapter.borrow_tensor(arena.resolve(packet.query_offset, 8192),
                                  [2, 16, 128], [2048, 128, 1],
                                  torch.cuda.current_device(), 'bfloat16')
        out = adapter.borrow_tensor(arena.resolve(packet.output_offset, 8192),
                                    [2, 16, 128], [2048, 128, 1],
                                    torch.cuda.current_device(), 'bfloat16')
        kv = packet.backend.kv_layers.read(packet.layer.layer_id).kv()
        borrowed.append((q, out, kv))
        calls.append((packet, q, kv, out))
    torch.cuda.synchronize()
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        with torch.cuda.graph(graph, stream=stream):
            for packet, q, kv, out in calls:
                packet.wrapper.run(q, kv, out=out,
                                   k_scale=packet.layer.k_scale_float,
                                   v_scale=packet.layer.v_scale_float)
        torch.cuda.synchronize()
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != 128:
        raise ValueError(f'batch-2 attention emitted {len(ordered)} nodes, expected 128')
    by_id = {node.id: node for node in structure.nodes}
    # uint_fastdiv, pointer alignment, and terminal bool padding in the fixed
    # 384B C++ struct. The actual implementation leaves these bytes undefined.
    padding = set(range(156, 160)) | set(range(364, 368)) | set(range(381, 384))
    mismatches = []
    for packet, attention_node, merge_node in zip(
            packets, ordered[::2], ordered[1::2]):
        for node_id, handle, family in (
                (packet.node_id, attention_node, 'attention'),
                (packet.offsets['merge_node_id'], merge_node, 'merge')):
            record = dict(adapter.kernel_record(int(handle)))
            original = by_id[node_id]
            if (tuple(record.get('geometry', ())) != original.launch
                    or tuple(record.get('function_attributes', ()))
                    != original.function_attributes):
                raise ValueError(f'current batch-2 {family} launch differs at {node_id}')
            if family == 'attention':
                args = record.get('arguments', ())
                if len(args) != 1 or args[0].get('size') != 384:
                    raise ValueError('current batch-2 attention packet ABI changed')
                actual = args[0]['bytes']
                differences = [i for i, (a, b) in enumerate(zip(packet.blob, actual))
                               if a != b]
                meaningful = [i for i in differences if i not in padding]
                if meaningful:
                    mismatches.append({'layer': packet.layer.layer_id,
                                       'offsets': meaningful[:24],
                                       'count': len(meaningful),
                                       'packed_sm_scale': struct.unpack_from('<d', packet.blob, 232)[0],
                                       'actual_sm_scale': struct.unpack_from('<d', actual, 232)[0],
                                       'packed_total_rows_ptr': hex(struct.unpack_from('<Q', packet.blob, 364)[0]),
                                       'actual_total_rows_ptr': hex(struct.unpack_from('<Q', actual, 364)[0]),
                                       'int_workspace_ptr': hex(packet.tensors[6][1]),
                                       'plan': packet.plan})
    if mismatches:
        raise ValueError(f'batch-2 current attention semantic mismatch: {mismatches[:3]}')
    for packet in packets:
        packet.require_live()
    if runner.graph63_decode_capture_calls != 0:
        raise ValueError('full model capture occurred in batch-2 attention probe')
    return {
        'packets': len(packets), 'local_attention_nodes': len(ordered),
        'semantic_matches': len(packets),
        'ignored_cpp_padding_offsets': sorted(padding),
        'offsets_sha256': hashlib.sha256(offsets_bytes).hexdigest(),
        'packer_sha256': hashlib.sha256(library_path.read_bytes()).hexdigest(),
        'full_model_capture_calls': runner.graph63_decode_capture_calls,
    }, (graph, stream, borrowed, packets)
