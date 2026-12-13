"""Opt-in disposable-worker probe of no-model-capture graph-63 resources.

Called once from the isolated SGLang worktree after static startup.  It never
publishes a graph; failure is fatal to that experimental worker.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_activation_layout import (
    REGION_BASE, REGION_BYTES, materialize_graph63_activations,
)
from ember.research.graph63_attention_packet import (
    Graph63PacketLibrary, build_graph63_attention_packet,
    load_graph63_attention_offsets, prepare_graph63_alibi,
)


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


def run(runner, parallel):
    if (os.environ.get('EMBER_GRAPH63_LIVE_OWNER_PROBE') != '1' or
            parallel.tp_size != 4 or
            runner.graph63_static_decode_runner is None):
        raise ValueError('graph-63 probe requires isolated TP4 static startup')
    import torch
    from foundry import ops

    scope = BindingScope(parallel.tp_rank, 4, 'tp4-current-probe',
                         f'pid-{os.getpid()}', torch.cuda.current_device(),
                         'disposable-worker', 'qwen3-graph63-fixed')
    root = Path(os.environ['EMBER_GRAPH63_PROBE_DIR'])
    if not root.is_dir():
        raise ValueError('graph-63 probe output directory missing')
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
        # Startup has no requests. This diagnostic callback is not a serving
        # mutation gate; all resources are discarded with the worker. The
        # plan now allocates after the graph activation span is reserved.
        held = runner.prepare_graph63_first_plan(
            binding_scope=scope, no_active_work=lambda: None)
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
        result['packets'] = len(packets)
        result['packet_sha256'] = [hashlib.sha256(p.blob).hexdigest()
                                   for p in packets]
        result['capture_calls_after'] = runner.graph63_decode_capture_calls
        if result['capture_calls_after'] != 0:
            raise ValueError('full decode capture occurred during current-owner probe')
        result['full_model_capture_used'] = False
        _held.append((held, alibi, arena, packets))
        result['status'] = 'prepared-current-parameters'
    except BaseException as error:
        result['status'] = 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        if held is not None:
            held.close()
        raise
    finally:
        path.write_text(json.dumps(result, indent=2) + '\n')
