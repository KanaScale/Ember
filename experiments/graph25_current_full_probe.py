"""Build batch39 using current operators, Framework attention and registered pull."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ember.graph63_attention_packet import prepare_graph63_alibi
from experiments.graph63_current_attention_lowering import (
    lower_graph63_attention, summary as attention_summary,
)
from experiments.graph63_current_norm_lowering import (
    lower_graph63_norms, summary as norm_summary,
)
from experiments.graph63_current_tail_lowering import (
    lower_graph63_tail, summary as tail_summary,
)
from experiments.graph63_current_native_probe import (
    _precompile_embedding, _precompile_logits_tail,
)
from experiments.graph63_current_operator_lowering import register_current_capture_records


def run_full_graph(runner, scope, held, arena, adapter, ops, structure,
                   registry, operator_nodes, ca_comm, *, assets: Path,
                   graph_index: int = 25, pull_nodes=(), shared_resources=None, operator_capture=None,
                   before_native_build=None, validate_output=True):
    import torch
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    if graph_index not in range(64):
        raise ValueError('unsupported current full graph shape')
    batch_size = 64 - graph_index
    attention_offsets = assets / f'attention-offsets-{graph_index}.json'
    norm_offsets = assets / f'norm-offsets-{graph_index}.json'
    tail_offsets = assets / f'tail-offsets-{graph_index}.json'
    recipe = assets / f'semantic-recipe-{graph_index}.json'
    from experiments.current_graph_sources import read_source
    sources = {p.name: hashlib.sha256(read_source(graph_index, p)).hexdigest()
               for p in (attention_offsets, norm_offsets, tail_offsets, recipe)}
    from experiments.graph25_current_attention import prepare_calls
    setup_capture, setup_nodes = None, ()
    if graph_index == 0:
        from experiments.graph0_current_alibi import prepare_current_alibi
        setup_capture = prepare_current_alibi(runner, scope, arena, adapter, ops, structure)
        setup_nodes = register_current_capture_records(setup_capture, registry,
            expected_nodes=3, source='attention_setup', graph_index=0)
    alibi = prepare_graph63_alibi(held)
    packets = prepare_calls(held, arena, attention_offsets, alibi, graph_index=graph_index)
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
    if any(len(r['arguments']) != 1 or r['arguments'][0]['size'] != 384
           for r in attention.records if r['family'] == 'attention'):
        raise ValueError('current Framework attention ABI changed')
    attention_nodes = register_current_capture_records(
        attention, registry, expected_nodes=128,
        source='attention', graph_index=graph_index)
    _precompile_embedding(runner, batch_size=batch_size)
    _precompile_logits_tail(runner, batch_size=batch_size)
    tail = lower_graph63_tail(
        runner, source_path=tail_offsets, arena=arena,
        adapter=adapter, ops=ops, structure=structure, graph_index=graph_index)
    tail_nodes = register_current_capture_records(
        tail, registry, expected_nodes=3, source='tail', graph_index=graph_index)
    if graph_index >= 26:
        from experiments.graph63_current_tail_functions import resolve_current_tail_functions
        from experiments.graph63_current_full_graph import produce_graph63_current_rank
        tail_source = json.loads(read_source(graph_index, tail_offsets))
        if __import__('os').environ.get('EMBER_CURRENT_CAPTURED_PUSH_FUNCTION') == '1':
            from experiments.graph63_current_tail_functions import prepare_current_push_function
            tail_functions = prepare_current_push_function(scope, comm=ca_comm,
                structure=structure, tail_source=tail_source, ops=ops, adapter=adapter,
                graph_index=graph_index)
        else:
            tail_functions = resolve_current_tail_functions(scope, structure=structure,
                tail_source=tail_source, ops=ops, adapter=adapter, graph_index=graph_index,
                families=('push',))
        sections, graph_owners = produce_graph63_current_rank(scope=scope, runner=runner,
            structure=structure, arena=arena, registry=registry, current_nodes=operator_nodes,
            norm_nodes=norm_nodes, attention_nodes=attention_nodes, tail_nodes=tail_nodes,
            tail_functions=tail_functions, tail_source=tail_source, ops=ops, ca_comm=ca_comm,
            graph_index=graph_index, operator_capture=operator_capture,
            memset_source_bytes=(assets/'graph8-memset-layout.json').read_bytes() if graph_index==56 else None)
    else:
        from ember.current_v2_sections import (CURRENT_OWNER_DEDUPED_SO_SHA256, CURRENT_MEMSET_SO_SHA256,
            CurrentAllocator, CurrentEventNode, CurrentOutput, CurrentV2SingleGraph)
        from ember.gemm_calls import TensorView
        from ember.graph63_activation_layout import REGION_BASE, REGION_BYTES
        from ember.resource_manifest import ResourceCatalog, StorageSpec
        from experiments.graph63_current_full_graph import ProbeOwner, _AddressProvider
        output = static.buffers.next_token_logits_buffer[:batch_size]
        event = torch.cuda.Event(enable_timing=False)
        if shared_resources is None:
            owner = ProbeOwner(scope, arena, output, output.data_ptr(), event, batch_size)
            output_bytes = 607744 * batch_size
            catalog = ResourceCatalog(scope).materialize(
                (StorageSpec('output.logits', output_bytes, 'float32', alignment=16),),
                _AddressProvider(scope, {'output.logits': (output.data_ptr(), output_bytes, owner)}))
        else:
            owner, catalog = shared_resources
            owner.require_live(scope)
        event_id, = [n.id for n in structure.nodes if n.kind in (3, 4)]
        output_view = TensorView('output.logits', 0, (batch_size, 151936), (151936, 1), 'float32')
        cursor = REGION_BASE + ops.get_current_alloc_offset()
        from ember.batch_current_binding import CurrentCaptureBatch, produce_batch_current
        if isinstance(operator_nodes, CurrentCaptureBatch):
            batches = (operator_nodes, norm_nodes, attention_nodes, tail_nodes, pull_nodes)
            if setup_nodes: batches += (setup_nodes,)
            sections = produce_batch_current(structure=structure, scope=scope, batches=batches,
                catalog=catalog, events=(CurrentEventNode(event_id, 0, 2, scope, owner),),
                output=CurrentOutput(output_view, 6, 1, False, 151936*batch_size, 4, scope, owner),
                allocator=CurrentAllocator(REGION_BASE, REGION_BYTES, cursor, cursor, (), scope, owner),
                topology_key=f'graph_{graph_index}',
                skip_repeated_checks=__import__('os').environ.get('EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS') == '1')
            graph = None
        else:
            kernels = tuple(operator_nodes) + tuple(norm_nodes) + tuple(attention_nodes) + tuple(tail_nodes) + tuple(pull_nodes) + tuple(setup_nodes)
            if len(kernels) != sum(n.kind == 0 for n in structure.nodes) or len(pull_nodes) != 129:
                raise ValueError('batch39 kernel coverage incomplete')
            graph = CurrentV2SingleGraph(structure, structure.structural_sha256, scope,
                catalog, registry, kernels, (CurrentEventNode(event_id, 0, 2, scope, owner),),
                CurrentOutput(output_view, 6, 1, False, 151936 * batch_size, 4, scope, owner),
                (), CurrentAllocator(REGION_BASE, REGION_BYTES, cursor, cursor, (), scope, owner),
                f'graph_{graph_index}', output_view, required_push_nodes=(),
                so_sha256=(CURRENT_MEMSET_SO_SHA256 if __import__('os').environ.get('EMBER_CURRENT_SOURCE_MANIFEST') else CURRENT_OWNER_DEDUPED_SO_SHA256), expected_generator_count=0)
            sections = graph.produce()
        graph_owners = (owner, catalog, graph, pull_nodes, setup_capture, setup_nodes)
    if before_native_build is not None:
        before_native_build()
    print(f'[Ember rank {scope.rank}] native build begin', flush=True)
    native = ops.build_current_v2_graph(
        sections, torch.cuda.graph_pool_handle(), ops.get_current_alloc_offset())
    print(f'[Ember rank {scope.rank}] native build complete', flush=True)
    if not validate_output:
        return dict(sources=sources, nodes=len(structure.nodes),
                    functions=len(sections.current_functions), native_graph_built=True,
                    output_validation='deferred_to_service',
                    full_model_capture_calls=runner.graph63_decode_capture_calls), (
                    alibi, packets, norms, norm_nodes, attention, attention_nodes,
                    tail, tail_nodes, sections, graph_owners, native)
    output_slot = static.buffers.next_token_logits_buffer[:batch_size]
    output_slot.fill_(float('nan'))
    torch.cuda.synchronize()
    before_nan = bool(torch.isnan(output_slot).all().item())
    if not before_nan:
        raise ValueError('failed to poison batch-39 output before native replay')
    print(f'[Ember rank {scope.rank}] native replay begin', flush=True)
    native.replay()
    torch.cuda.synchronize()
    print(f'[Ember rank {scope.rank}] native replay complete', flush=True)
    graph_logits = output_slot.detach().clone()
    after_finite = bool(torch.isfinite(graph_logits).all().item())
    if not after_finite:
        raise ValueError('batch-39 native graph did not overwrite logits sentinel')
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
        raise ValueError('batch-39 native/eager output shape mismatch')
    error = (graph_logits.float() - reference.float()).abs()
    matched = bool(torch.allclose(graph_logits, reference, atol=0.05, rtol=0.005))
    if runner.graph63_decode_capture_calls != 0 or not matched:
        raise ValueError('batch-39 graph output or full capture invariant failed')
    result = {
        'sources': sources,
        'norm': norm_summary(norms),
        'attention': attention_summary(attention),
        'attention_parameter_source': 'current_framework_wrapper_run',
        'tail': tail_summary(tail),
        'attention_setup_nodes': len(setup_nodes),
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
                    attention_nodes, tail, tail_nodes,
                    sections, graph_owners, native)
