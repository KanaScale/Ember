"""Produce and replay Graph 62 from four rank-local current preparations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ember.research.graph62_attention_packet import (
    Graph62PacketLibrary, build_graph62_attention_packets,
    load_graph62_attention_offsets,
)
from ember.research.graph63_attention_packet import prepare_graph63_alibi
from experiments.graph63_current_attention_lowering import (
    lower_graph63_attention, summary as attention_summary,
)
from experiments.graph63_current_norm_lowering import (
    lower_graph63_norms, summary as norm_summary,
)
from experiments.graph63_current_tail_functions import (
    SYMBOLS, resolve_current_tail_functions,
)
from experiments.graph63_current_tail_lowering import (
    lower_graph63_tail, summary as tail_summary,
)
from experiments.graph63_current_full_graph import produce_graph63_current_rank
from experiments.graph63_current_native_probe import (
    _precompile_embedding, _precompile_logits_tail,
)
from experiments.graph63_current_operator_lowering import register_current_capture_records


def run_full_graph(runner, scope, held, arena, adapter, ops, structure,
                   registry, operator_nodes, ca_comm, *, assets: Path,
                   graph_index: int = 62, operator_capture=None):
    import torch
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    if graph_index not in (62, 56):
        raise ValueError('unsupported current full graph shape')
    batch_size = 64 - graph_index
    attention_offsets = assets / f'attention-offsets-{graph_index}.json'
    norm_offsets = assets / f'norm-offsets-{graph_index}.json'
    tail_offsets = assets / f'tail-offsets-{graph_index}.json'
    packet_library = Path(__import__('os').environ['EMBER_GRAPH62_PACKET_LIBRARY'])
    recipe = assets / f'semantic-recipe-{graph_index}.json'
    memset_source = (assets / 'graph8-memset-layout.json'
                     if graph_index == 56 else None)
    if memset_source is not None:
        sources_extra = {memset_source.name: hashlib.sha256(memset_source.read_bytes()).hexdigest()}
    else:
        sources_extra = {}
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (attention_offsets, norm_offsets, tail_offsets,
                         packet_library, recipe)}
    sources.update(sources_extra)
    alibi = prepare_graph63_alibi(held)
    packets = build_graph62_attention_packets(
        held=held, arena=arena,
        offsets=load_graph62_attention_offsets(
            attention_offsets.read_bytes(), graph_index=graph_index),
        alibi_lookup=alibi.lookup,
        packer=Graph62PacketLibrary(packet_library, graph_index=graph_index),
        graph_index=graph_index)
    static = runner.graph63_static_decode_runner
    for name, value in (('input_ids', 1), ('positions', 0),
                        ('req_pool_indices', 0), ('seq_lens', 1),
                        ('out_cache_loc', 0)):
        getattr(static.buffers, name)[:batch_size].fill_(value)
    runner.req_to_token_pool.req_to_token[0, 0] = 0
    static.buffers.seq_lens_cpu[:batch_size].fill_(1)
    wrapper = packets[0].wrapper
    indptr = torch.arange(batch_size + 1, device='cuda', dtype=torch.int32)
    wrapper._qo_indptr_buf[:batch_size + 1].copy_(indptr)
    wrapper._paged_kv_indptr_buf[:batch_size + 1].copy_(indptr)
    wrapper._paged_kv_indices_buf[:batch_size].zero_()
    wrapper._paged_kv_last_page_len_buf[:batch_size].fill_(1)
    torch.cuda.synchronize()

    norms = lower_graph63_norms(
        runner.model, source_path=norm_offsets, arena=arena,
        adapter=adapter, ops=ops, structure=structure, graph_index=graph_index)
    norm_nodes = register_current_capture_records(
        norms, registry, expected_nodes=129, source='norm', graph_index=graph_index)
    attention = lower_graph63_attention(
        runner, packets=packets, recipe_path=recipe,
        arena=arena, adapter=adapter, ops=ops, structure=structure,
        graph_index=graph_index)
    padding = set(range(156, 160)) | set(range(364, 368)) | set(range(381, 384))
    semantic_matches = 0
    for record in attention.records:
        if record['family'] != 'attention':
            continue
        expected = packets[record['layer_id']].blob
        actual = record['arguments'][0]['bytes']
        if (len(actual) != 384 or any(a != b for i, (a, b) in
                                       enumerate(zip(expected, actual))
                                       if i not in padding)):
            raise ValueError(f'current batch-{batch_size} attention packet differs '
                             f'at layer {record["layer_id"]}')
        semantic_matches += 1
    if semantic_matches != 64:
        raise ValueError('incomplete current attention packet semantic gate')
    attention_nodes = register_current_capture_records(
        attention, registry, expected_nodes=128,
        source='attention', graph_index=graph_index)
    _precompile_embedding(runner, batch_size=batch_size)
    _precompile_logits_tail(runner, batch_size=batch_size)
    tail_source = json.loads(tail_offsets.read_bytes())
    tail_functions = resolve_current_tail_functions(
        scope, structure=structure, tail_source=tail_source,
        ops=ops, adapter=adapter, graph_index=graph_index)
    tail = lower_graph63_tail(
        runner, source_path=tail_offsets, arena=arena,
        adapter=adapter, ops=ops, structure=structure, graph_index=graph_index)
    tail_nodes = register_current_capture_records(
        tail, registry, expected_nodes=3, source='tail', graph_index=graph_index)
    sections, graph_owners = produce_graph63_current_rank(
        scope=scope, runner=runner, structure=structure, arena=arena,
        registry=registry, current_nodes=operator_nodes,
        norm_nodes=norm_nodes, attention_nodes=attention_nodes,
        tail_nodes=tail_nodes, tail_functions=tail_functions,
        tail_source=tail_source, ops=ops, ca_comm=ca_comm,
        graph_index=graph_index,
        memset_source_bytes=memset_source.read_bytes() if memset_source else None,
        operator_capture=operator_capture)
    print(f'[Ember rank {scope.rank}] native build begin', flush=True)
    native = ops.build_current_v2_graph(
        sections, torch.cuda.graph_pool_handle(), ops.get_current_alloc_offset())
    print(f'[Ember rank {scope.rank}] native build complete', flush=True)
    output_slot = static.buffers.next_token_logits_buffer[:batch_size]
    output_slot.fill_(float('nan'))
    torch.cuda.synchronize()
    before_nan = bool(torch.isnan(output_slot).all().item())
    if not before_nan:
        raise ValueError('failed to poison batch-2 output before native replay')
    print(f'[Ember rank {scope.rank}] native replay begin', flush=True)
    native.replay()
    torch.cuda.synchronize()
    print(f'[Ember rank {scope.rank}] native replay complete', flush=True)
    graph_logits = output_slot.detach().clone()
    after_finite = bool(torch.isfinite(graph_logits).all().item())
    if not after_finite:
        raise ValueError('batch-2 native graph did not overwrite logits sentinel')
    forward_batch, backend, _ = static.capture_prepare(
        batch_size, num_tokens=batch_size)
    with forward_context(ForwardContext(attn_backend=backend),
                         forward_batch=forward_batch):
        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
        eager = runner.model(forward_batch.input_ids,
                             forward_batch.positions, forward_batch)
    torch.cuda.synchronize()
    reference = eager.next_token_logits.detach().clone()
    if tuple(reference.shape) != (batch_size, 151936) or reference.shape != graph_logits.shape:
        raise ValueError('batch-2 native/eager output shape mismatch')
    error = (graph_logits.float() - reference.float()).abs()
    matched = bool(torch.allclose(graph_logits, reference, atol=0.05, rtol=0.005))
    if runner.graph63_decode_capture_calls != 0 or not matched:
        raise ValueError('batch-2 graph output or full capture invariant failed')
    result = {
        'sources': sources,
        'norm': norm_summary(norms),
        'attention': attention_summary(attention),
        'attention_packet_semantic_matches': semantic_matches,
        'tail': tail_summary(tail),
        'nodes': len(structure.nodes), 'functions': len(sections.current_functions),
        'native_graph_built': True,
        'output_shape': list(graph_logits.shape),
        'all_nan_before_replay': before_nan,
        'all_finite_after_replay': after_finite,
        'max_abs_error': float(error.max().item()),
        'mean_abs_error': float(error.mean().item()),
        'allclose_atol_0_05_rtol_0_005': matched,
        'full_model_capture_calls': runner.graph63_decode_capture_calls,
    }
    return result, (alibi, packets, norms, norm_nodes, attention,
                    attention_nodes, tail_functions, tail, tail_nodes,
                    sections, graph_owners, native)
