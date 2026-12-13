"""Opt-in disposable-worker probe of current graph-63 operator lowering.

Called once from the isolated SGLang worktree after static startup.  It never
publishes a graph; failure is fatal to that experimental worker.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_activation_layout import (
    REGION_BASE, REGION_BYTES, materialize_graph63_activations,
)
from ember.research.graph63_attention_packet import (
    Graph63PacketLibrary, build_graph63_attention_packet,
    load_graph63_attention_offsets, prepare_graph63_alibi,
)
from ember.research.representative_graph_source import read_representative_graph
from ember.research.kernel_registry import KernelRegistry
from experiments.graph63_current_operator_lowering import (
    lower_graph63_operators, register_current_operator_capture,
    register_current_capture_records,
    summary as operator_summary,
)
from experiments.graph63_current_attention_lowering import (
    lower_graph63_attention, summary as attention_summary,
)
from experiments.graph63_current_norm_lowering import (
    lower_graph63_norms, summary as norm_summary,
)
from experiments.graph63_current_tail_functions import SYMBOLS, resolve_current_tail_functions
from experiments.graph63_current_tail_lowering import (
    lower_graph63_tail, summary as tail_summary,
)
from experiments.graph63_current_full_graph import produce_graph63_current_rank


_held = []


class _ProbeVmmLease:
    region_base = REGION_BASE
    region_nbytes = REGION_BYTES

    def __init__(self, scope, runner, state):
        self.scope = scope
        self.runner = runner
        self.state = state

    def require_live(self, scope):
        self.scope.require_same(scope)
        from foundry.integration.sglang.runtime import get_state
        if (get_state() is not self.state or
                not self.state.layout_started or
                self.runner.graph63_static_decode_runner is None or
                self.runner.graph63_decode_capture_calls != 0):
            raise RuntimeError('current graph-63 VMM owner changed')


def _begin_current_layout(runner, ops):
    from foundry.integration.sglang import hooks, runtime
    from foundry.integration.sglang.config import (
        CUDAGraphExtensionMode, get_graph_extension_mode,
    )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        flashinfer_tactics_cache_for_persistence,
    )
    mode = get_graph_extension_mode()
    state = runtime.get_state()
    if (mode != CUDAGraphExtensionMode.SAVE or state is None or
            state.layout_started or runner.graph63_decode_capture_calls != 0):
        raise RuntimeError('graph-63 layout requires fresh Foundry SAVE state')
    before = ops.get_current_alloc_offset()
    # The qualified Foundry capture scope calls this before its first graph.
    # It bootstraps collective connections and marks the deterministic start,
    # but does not capture a model forward or read any rank graph archive.
    hooks._begin_graph_layout(
        runner.model, mode, flashinfer_tactics_cache_for_persistence(runner))
    if not state.layout_started:
        raise RuntimeError('Foundry did not start the graph-63 VMM layout')
    return state, before, ops.get_current_alloc_offset()


def _seed_disposable_inputs(runner, packets):
    """Keep diagnostic capture execution in-bounds in an unserved worker."""
    import torch

    buffers = runner.graph63_static_decode_runner.buffers
    for name, value in (('input_ids', 1), ('positions', 0),
                        ('req_pool_indices', 0), ('seq_lens', 1),
                        ('out_cache_loc', 0)):
        tensor = getattr(buffers, name)
        tensor.fill_(value)
    runner.req_to_token_pool.req_to_token[0, 0] = 0
    buffers.seq_lens_cpu[:1].fill_(1)
    if len(packets) != 64 or len({id(packet.wrapper) for packet in packets}) != 1:
        raise ValueError('diagnostic attention wrapper is not shared across graph 63')
    wrapper = packets[0].wrapper
    indptr = torch.tensor([0, 1], device='cuda', dtype=torch.int32)
    wrapper._qo_indptr_buf[:2].copy_(indptr)
    wrapper._paged_kv_indptr_buf[:2].copy_(indptr)
    wrapper._paged_kv_indices_buf[0] = 0
    wrapper._paged_kv_last_page_len_buf[0] = 1
    torch.cuda.synchronize()


def _precompile_embedding(runner, batch_size=1):
    """Compile this rank's actual embedding specialization without model forward."""
    import torch
    from foundry.integration.sglang import runtime
    from sglang.kernels.ops.embeddings.vocab_parallel_embedding import (
        vocab_parallel_embedding,
    )

    embedding = runner.model.model.embed_tokens
    shard = embedding.shard_indices
    inputs = runner.graph63_static_decode_runner.buffers.input_ids[:batch_size]
    with runtime.allocation_region_suspended():
        output = vocab_parallel_embedding(
            inputs, embedding.weight,
            shard.org_vocab_start_index, shard.org_vocab_end_index,
            shard.num_org_vocab_padding, shard.added_vocab_start_index,
            shard.added_vocab_end_index)
        torch.cuda.synchronize()
    if tuple(output.shape) != (batch_size, 5120):
        raise ValueError('current embedding specialization output shape changed')


def _precompile_logits_tail(runner, batch_size=1):
    """Compile only the current symmetric gather and logits cast variants."""
    import torch
    import torch.distributed as dist
    from foundry.integration.sglang import runtime
    from sglang.kernels.ops.activation.softcap import (
        cast_to_float32_logits, softcap_to_float32_logits,
    )
    from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
        MultimemAllGatherState, all_gather_inner,
    )

    processor = runner.model.logits_processor
    gatherer = processor._logits_gatherer
    state = gatherer._state
    if (not isinstance(state, MultimemAllGatherState)
            or state.world_size != 4 or state.hidden_dim != 151936):
        raise ValueError('current graph-63 symmetric logits gather owner missing')
    with runtime.allocation_region_suspended():
        inputs = torch.zeros((batch_size, 37984), device='cuda', dtype=torch.bfloat16)
        dist.barrier(group=state.group)
        gathered = all_gather_inner(
            state, inputs, tp_hidden_dim=state.hidden_dim,
            skip_entry_sync=gatherer._skip_entry_sync, safe=False)
        output = torch.empty((batch_size, 151936), device='cuda', dtype=torch.float32)
        if processor.final_logit_softcapping is None:
            cast_to_float32_logits(gathered, output)
        else:
            softcap_to_float32_logits(
                gathered, processor.final_logit_softcapping, output)
        torch.cuda.synchronize()
    if tuple(gathered.shape) != (batch_size, 151936):
        raise ValueError('current gathered logits shape changed')


def run(runner, parallel):
    if (os.environ.get('EMBER_GRAPH63_LIVE_OWNER_PROBE') != '1' or
            parallel.tp_size != 4 or
            runner.graph63_static_decode_runner is None):
        raise ValueError('graph-63 probe requires isolated TP4 static startup')
    import torch
    from foundry import ops
    from sglang.srt.distributed.parallel_state import get_tp_group

    root = Path(os.environ['EMBER_GRAPH63_PROBE_DIR'])
    if not root.is_dir():
        raise ValueError('graph-63 probe output directory missing')
    ca_comm = get_tp_group().ca_comm
    scope = BindingScope(parallel.tp_rank, 4, ca_comm.group.group_name,
                         root.name, torch.cuda.current_device(),
                         'disposable-worker', 'qwen3-graph63-fixed')
    path = root / f'rank-{scope.rank}.json'
    if path.exists():
        raise ValueError('graph-63 rank probe output already exists')
    result = {'status': 'started', 'rank': scope.rank,
              'full_model_capture_used': 'unknown',
              'target_rank_archive_read': 'not_traced',
              'scope_generation': scope.generation,
              'startup_phase': runner.graph63_static_prep_phase,
              'capture_calls': runner.graph63_decode_capture_calls,
              'sources': {}}
    marks = {'probe_start': time.monotonic_ns()}
    result['stage_marks_monotonic_ns'] = marks

    def mark(stage):
        marks[stage] = time.monotonic_ns()

    held = None
    try:
        state, result['cursor_before_bootstrap'], result['cursor_before'] = (
            _begin_current_layout(runner, ops))
        layout_path = Path(os.environ['EMBER_GRAPH63_SHARED_LAYOUT'])
        offsets_path = Path(os.environ['EMBER_GRAPH63_ATTENTION_OFFSETS'])
        library_path = Path(os.environ['EMBER_GRAPH63_PACKET_LIBRARY'])
        for label, source in (('layout', layout_path), ('offsets', offsets_path),
                              ('library', library_path)):
            result['sources'][label] = hashlib.sha256(source.read_bytes()).hexdigest()
        vmm = _ProbeVmmLease(scope, runner, state)
        arena = materialize_graph63_activations(
            layout_path.read_bytes(), scope=scope, lease=vmm, ops=ops)
        result['cursor_after'] = ops.get_current_alloc_offset()
        mark('vmm_ready')
        # Startup has no requests. This diagnostic callback is not a serving
        # mutation gate; all resources are discarded with the worker. The
        # plan now allocates after the graph activation span is reserved.
        held = runner.prepare_graph63_first_plan(
            binding_scope=scope, no_active_work=lambda: None)
        mark('first_plan_ready')
        result['first_plan'] = {
            'graph_ready': held.probe['graph_ready'],
            'wrapper_count': held.probe['first_plan_count'],
            'fast_replan_count': held.probe['fast_replan_count'],
        }
        alibi = prepare_graph63_alibi(held)
        result['alibi_prepared'] = True
        offsets = load_graph63_attention_offsets(offsets_path.read_bytes())
        packer = Graph63PacketLibrary(library_path)
        packets = []
        for row in offsets:
            layer = runner.model.model.layers[row.layer_id].self_attn.attn
            packet = build_graph63_attention_packet(
                held=held, arena=arena, layer=layer, offsets=row,
                alibi_lookup=alibi.lookup, packer=packer)
            packets.append(packet)
        for packet in packets:
            packet.require_live()
        _seed_disposable_inputs(runner, packets)
        for packet in packets:
            packet.require_live()
        mark('attention_packets_ready')
        result['diagnostic_inputs_seeded'] = True
        result['packets'] = len(packets)
        result['packet_sha256'] = [hashlib.sha256(p.blob).hexdigest()
                                   for p in packets]
        result['capture_calls_after'] = runner.graph63_decode_capture_calls
        if result['capture_calls_after'] != 0:
            raise ValueError('full decode capture occurred during current-owner probe')
        result['full_model_capture_used'] = False
        sys.path.insert(0, os.environ['EMBER_GRAPH63_ADAPTER_DIR'])
        import ember_gemm_resource_view as adapter
        structure = read_representative_graph(
            Path(os.environ['EMBER_GRAPH63_REPRESENTATIVE_GRAPH']),
            representative_rank=0)
        if len(structure.nodes) != 1095 or len(structure.edges) != 1094:
            raise ValueError('representative graph-63 topology changed')
        operators = lower_graph63_operators(
            runner.model,
            recipe_path=Path(os.environ['EMBER_GRAPH63_OPERATOR_RECIPE']),
            missing_recipe_path=Path(os.environ['EMBER_GRAPH63_MISSING_RECIPE']),
            layout_bytes=layout_path.read_bytes(), arena=arena, scope=scope,
            adapter=adapter, ops=ops, structure=structure)
        result['operator_lowering'] = operator_summary(operators)
        registry = KernelRegistry(scope)
        current_nodes = register_current_operator_capture(operators, registry)
        mark('operators_registered')
        result['function_registration'] = {
            'nodes': len(current_nodes),
            'native_handles': sum(type(registry.resolve(node.requirement).function) is int
                                  for node in current_nodes),
        }
        result['cursor_after_operators'] = ops.get_current_alloc_offset()
        result['capture_calls_after_operators'] = runner.graph63_decode_capture_calls
        if (result['capture_calls_after_operators'] != 0
                or not result['cursor_after'] <= result['cursor_after_operators'] < REGION_BYTES):
            raise ValueError('full decode capture or invalid VMM cursor during operator lowering')
        norms = lower_graph63_norms(
            runner.model,
            source_path=Path(os.environ['EMBER_GRAPH63_NORM_SOURCE']),
            arena=arena, adapter=adapter, ops=ops, structure=structure)
        result['norm_lowering'] = norm_summary(norms)
        norm_nodes = register_current_capture_records(
            norms, registry, expected_nodes=129, source='norm')
        mark('norms_registered')
        result['function_registration']['nodes'] += len(norm_nodes)
        result['function_registration']['native_handles'] += sum(
            type(registry.resolve(node.requirement).function) is int
            for node in norm_nodes)
        result['capture_calls_after_norms'] = runner.graph63_decode_capture_calls
        result['cursor_after_norms'] = ops.get_current_alloc_offset()
        if (result['capture_calls_after_norms'] != 0
                or not result['cursor_after_operators'] <= result['cursor_after_norms'] < REGION_BYTES):
            raise ValueError('full decode capture or invalid VMM cursor during norm lowering')
        attention = lower_graph63_attention(
            runner, packets=packets,
            recipe_path=Path(os.environ['EMBER_GRAPH63_MISSING_RECIPE']),
            arena=arena, adapter=adapter, ops=ops, structure=structure)
        result['attention_lowering'] = attention_summary(attention)
        attention_nodes = register_current_capture_records(
            attention, registry, expected_nodes=128, source='attention')
        mark('attention_registered')
        result['function_registration']['nodes'] += len(attention_nodes)
        result['function_registration']['native_handles'] += sum(
            type(registry.resolve(node.requirement).function) is int
            for node in attention_nodes)
        result['capture_calls_after_attention'] = runner.graph63_decode_capture_calls
        result['cursor_after_attention'] = ops.get_current_alloc_offset()
        if (result['capture_calls_after_attention'] != 0
                or not result['cursor_after_norms'] <= result['cursor_after_attention'] < REGION_BYTES):
            raise ValueError('full decode capture or invalid VMM cursor during attention lowering')
        tail_path = Path(os.environ['EMBER_GRAPH63_TAIL_SOURCE'])
        tail_bytes = tail_path.read_bytes()
        result['sources']['tail_source'] = hashlib.sha256(tail_bytes).hexdigest()
        tail_source = json.loads(tail_bytes)
        _precompile_embedding(runner)
        _precompile_logits_tail(runner)
        mark('tail_precompiled')
        result['tail_function_candidates'] = {
            family: len(ops.find_current_functions(symbol))
            for family, symbol in SYMBOLS.items()}
        tail_functions = resolve_current_tail_functions(
            scope, structure=structure, tail_source=tail_source,
            ops=ops, adapter=adapter)
        result['tail_functions'] = {family: {
            'binary_sha256': function.binary_sha256,
            'abi_spans': list(function.parameter_spans),
            'library_kernel': function.library_kernel,
        } for family, function in tail_functions.items()}
        tail = lower_graph63_tail(
            runner, source_path=tail_path, arena=arena,
            adapter=adapter, ops=ops, structure=structure)
        result['tail_lowering'] = tail_summary(tail)
        tail_nodes = register_current_capture_records(
            tail, registry, expected_nodes=3, source='tail')
        mark('tail_registered')
        result['function_registration']['nodes'] += len(tail_nodes)
        result['function_registration']['native_handles'] += sum(
            type(registry.resolve(node.requirement).function) is int
            for node in tail_nodes)
        result['capture_calls_after_tail'] = runner.graph63_decode_capture_calls
        result['cursor_after_tail'] = ops.get_current_alloc_offset()
        if (result['capture_calls_after_tail'] != 0
                or not result['cursor_after_attention'] <= result['cursor_after_tail'] < REGION_BYTES):
            raise ValueError('full decode capture or invalid VMM cursor during tail lowering')
        # Timing-only disposable worker: keep the structural/native parser and
        # output checks, but skip repeated Python full-graph liveness scans.
        # This class is local to each worker process and the flag is opt-in.
        unchecked = os.environ.get('EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS') == '1'
        result['section_live_checks_skipped'] = unchecked
        if unchecked:
            from ember.research.current_v2_sections import ValidatedCurrentV2Sections

            def _skip_section_live_check(self):
                return None

            ValidatedCurrentV2Sections.require_live = _skip_section_live_check
        sections, graph_owners = produce_graph63_current_rank(
            scope=scope, runner=runner, structure=structure, arena=arena,
            registry=registry, current_nodes=current_nodes,
            norm_nodes=norm_nodes, attention_nodes=attention_nodes,
            tail_nodes=tail_nodes, tail_functions=tail_functions,
            tail_source=tail_source, ops=ops, ca_comm=ca_comm)
        mark('sections_produced')
        result['full_graph_sections'] = {
            'nodes': len(structure.nodes),
            'kernels': len(sections.current_functions),
            'bytes': len(sections.to_binary_for_cpu_test()),
            'structural_sha256': sections.structural_sha256,
        }
        mark('sections_validated')
        print(f'[Ember graph63 rank {scope.rank}] native build entered', flush=True)
        native = ops.build_current_v2_graph(
            sections, torch.cuda.graph_pool_handle(),
            ops.get_current_alloc_offset())
        mark('native_graph_built')
        result['native_graph_built'] = True
        print(f'[Ember graph63 rank {scope.rank}] native build completed', flush=True)
        # A single controlled graph replay uses the same seeded static inputs
        # as an eager full-model forward below. No model capture is performed.
        output_slot = (
            runner.graph63_static_decode_runner.buffers
            .next_token_logits_buffer[:1])
        output_slot.fill_(float('nan'))
        torch.cuda.synchronize()
        result['output_sentinel'] = {
            'all_nan_before_replay': bool(torch.isnan(output_slot).all().item()),
        }
        if not result['output_sentinel']['all_nan_before_replay']:
            raise ValueError('failed to poison graph-63 output before replay')
        native.replay()
        torch.cuda.synchronize()
        mark('sentinel_replay_complete')
        graph_logits = output_slot.clone()
        result['output_sentinel']['all_finite_after_replay'] = bool(
            torch.isfinite(graph_logits).all().item())
        if not result['output_sentinel']['all_finite_after_replay']:
            raise ValueError('native graph did not overwrite the logits sentinel')
        result['graph_output'] = {
            'finite': bool(torch.isfinite(graph_logits).all().item()),
            'argmax': int(graph_logits.argmax().item()),
            'sum': float(graph_logits.float().sum().item()),
        }
        print(f'[Ember graph63 rank {scope.rank}] native replay completed', flush=True)
        from sglang.srt.model_executor.forward_context import (
            ForwardContext, forward_context,
        )
        static = runner.graph63_static_decode_runner
        forward_batch, backend, _ = static.capture_prepare(1, num_tokens=1)
        with forward_context(
                ForwardContext(attn_backend=backend),
                forward_batch=forward_batch):
            backend.init_forward_metadata_out_graph(
                forward_batch, in_capture=True)
            eager = runner.model(
                forward_batch.input_ids, forward_batch.positions,
                forward_batch)
        torch.cuda.synchronize()
        reference = eager.next_token_logits.detach().clone()
        if reference.shape != graph_logits.shape:
            raise ValueError('native/eager full-model logits shape mismatch')
        difference = (graph_logits.float() - reference.float()).abs()
        result['output_comparison'] = {
            'max_abs': float(difference.max().item()),
            'mean_abs': float(difference.mean().item()),
            'reference_argmax': int(reference.argmax().item()),
            'reference_finite': bool(torch.isfinite(reference).all().item()),
            'allclose_atol_0_05_rtol_0_005': bool(torch.allclose(
                graph_logits, reference, atol=0.05, rtol=0.005)),
        }
        if (not result['graph_output']['finite']
                or not result['output_comparison']['reference_finite']
                or not result['output_comparison']['allclose_atol_0_05_rtol_0_005']):
            raise ValueError('native graph logits differ from eager full-model output')
        mark('eager_output_matched')
        print(f'[Ember graph63 rank {scope.rank}] model output matched', flush=True)
        result['capture_calls_after_native_build'] = runner.graph63_decode_capture_calls
        if result['capture_calls_after_native_build'] != 0:
            raise ValueError('full decode capture occurred during native graph build')
        if os.environ.get('EMBER_GRAPH63_SERVING_BRIDGE') == '1':
            retained = (held, alibi, arena, packets, tail_functions, operators,
                        norms, registry, current_nodes, norm_nodes, attention,
                        attention_nodes, tail, tail_nodes, sections, graph_owners)
            if os.environ.get('EMBER_GRAPH63_SHARED_PATH') == '1':
                from experiments.graph63_sharedpath_bridge import publish_current
                bridge = publish_current(runner, static, native, output_slot, retained)
            else:
                from experiments.graph63_current_serving_bridge import (
                    publish_current_graph63,
                )
                bridge = publish_current_graph63(
                    runner, static, native, output_slot, retained)
            result['serving_bridge'] = {
                'published': True,
                'capture_bs': bridge.capture_bs,
                'full_decode_capture_calls': runner.graph63_decode_capture_calls,
            }
            print(f'[Ember graph63 rank {scope.rank}] batch-1 bridge published',
                  flush=True)
        mark('probe_complete')
        _held.append((held, alibi, arena, packets, tail_functions, operators, norms, registry,
                      current_nodes, norm_nodes, attention, attention_nodes, tail, tail_nodes,
                      sections, graph_owners, native))
        result['status'] = 'validated-current-full-graph-output'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        if held is not None:
            held.close()
        raise
    finally:
        path.write_text(json.dumps(result, indent=2) + '\n')
