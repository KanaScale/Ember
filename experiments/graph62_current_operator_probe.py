"""Disposable TP4 startup probe for batch-2 current operator parameters.

This verifies only current rank operator-level lowering. It does not build or
replay the full model graph and therefore supplies no model-output claim.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_activation_layout import materialize_graph63_activations
from ember.research.kernel_registry import KernelRegistry
from ember.research.representative_graph_source import read_representative_graph
from experiments.graph63_current_native_probe import (
    _ProbeVmmLease, _begin_current_layout,
)
from experiments.graph63_current_operator_lowering import (
    lower_graph63_operators, register_current_operator_capture,
)


_held = []


def run(runner, parallel):
    if os.environ.get('EMBER_MULTI_CURRENT_GRAPHS') == '1':
        from experiments.graph_multi_current_probe import run as run_multi
        return run_multi(runner, parallel)
    import faulthandler
    faulthandler.dump_traceback_later(90, repeat=True)
    if (os.environ.get('EMBER_GRAPH62_OPERATOR_ONLY') != '1'
            or parallel.tp_size != 4
            or runner.graph63_static_decode_runner is None):
        raise ValueError('batch-2 operator probe requires static TP4 startup')
    import torch
    from foundry import ops
    from sglang.srt.distributed.parallel_state import get_tp_group

    graph_index = int(os.environ.get('EMBER_GRAPH_INDEX', '62'))
    if graph_index not in (62, 56, 25, 0):
        raise ValueError('unsupported current operator graph index')
    batch_size = 64 - graph_index
    expected_operator_nodes = 705 if graph_index in (25, 0) else 769
    root = Path(os.environ['EMBER_GRAPH63_PROBE_DIR'])
    scope = BindingScope(parallel.tp_rank, 4,
                         get_tp_group().ca_comm.group.group_name,
                         root.name, torch.cuda.current_device(),
                         'disposable-worker', f'qwen3-batch{batch_size}-fixed')
    result = {'rank': scope.rank, 'status': 'started',
              'full_model_capture_used': 'unknown',
              'target_rank_archive_read': False,
              'batch_size': batch_size, 'graph_index': graph_index,
              'sources': {}}
    output = root / f'rank-{scope.rank}.json'
    try:
        layout_path = Path(os.environ['EMBER_GRAPH63_SHARED_LAYOUT'])
        graph_path = Path(os.environ['EMBER_GRAPH62_REPRESENTATIVE_GRAPH'])
        recipe_path = Path(os.environ['EMBER_GRAPH62_OPERATOR_RECIPE'])
        missing_path = Path(os.environ['EMBER_GRAPH62_MISSING_RECIPE'])
        for name, path in (('layout', layout_path), ('graph', graph_path),
                           ('operator_recipe', recipe_path),
                           ('missing_recipe', missing_path)):
            result['sources'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        state, before, after = _begin_current_layout(runner, ops)
        result['vmm_cursor'] = {'before': before, 'after_bootstrap': after}
        arena = materialize_graph63_activations(
            layout_path.read_bytes(), scope=scope,
            lease=_ProbeVmmLease(scope, runner, state), ops=ops)
        structure = read_representative_graph(graph_path, representative_rank=0)
        expected_structure = {
            62: 'e72e7b46797a544563f7e88436f988a61017dcb817b34f99585877053d64e8e7',
            56: 'e99807d0f6281bc01338f292f2035a3f5c04d11664b9a652cd63a90239850176',
            0: 'faf130becc3d30bcb15c43cba99ab2b1b72c8bce8170d76623542eb307fa3fef',
            25: 'f2a7e74a61b1dd61c612b1c0ec046f54e18da78726784eae781def65cf15dbc2',
        }[graph_index]
        if (len(structure.nodes) != {62: 1159, 56: 1223, 25: 1095, 0: 1098}[graph_index]
                or structure.structural_sha256 != expected_structure):
            raise ValueError('batch-2 representative structure changed')
        import sys
        sys.path.insert(0, os.environ['EMBER_GRAPH63_ADAPTER_DIR'])
        import ember_gemm_resource_view as adapter
        capture = lower_graph63_operators(
            runner.model, recipe_path=recipe_path,
            missing_recipe_path=missing_path,
            layout_bytes=layout_path.read_bytes(),
            arena=arena, scope=scope, adapter=adapter, ops=ops,
            structure=structure, graph_index=graph_index, expected_nodes=expected_operator_nodes)
        registry = KernelRegistry(scope)
        if capture.memset_records:
            (root / f'rank-{scope.rank}-current-memsets.json').write_text(
                json.dumps(capture.memset_records, indent=2) + '\n')
        nodes = register_current_operator_capture(
            capture, registry, graph_index=graph_index)
        result.update(status='current-operator-parameters-validated',
                      current_nodes=len(nodes),
                      native_functions=sum(type(registry.resolve(
                          node.requirement).function) is int for node in nodes),
                      full_model_capture_used=False,
                      full_model_capture_calls=runner.graph63_decode_capture_calls,
                      structural_sha256=structure.structural_sha256)
        if result['native_functions'] != expected_operator_nodes or result['full_model_capture_calls'] != 0:
            raise ValueError('incomplete current batch-2 operator registration')
        if os.environ.get('EMBER_GRAPH62_SHAPE2_PLAN') == '1':
            from experiments.graph62_shape2_plan import probe_batch2_plan
            held = runner.prepare_graph63_first_plan(
                binding_scope=scope, no_active_work=lambda: None)
            result['batch2_plan'] = probe_batch2_plan(
                runner, held, batch_size=batch_size)
            if os.environ.get('EMBER_GRAPH62_ATTENTION_PACKET') == '1':
                if graph_index != 62:
                    raise ValueError('batch-8 packet requires qualified probe')
                from experiments.graph62_current_attention_probe import (
                    probe_batch2_attention,
                )
                result['batch2_attention'], attention_owners = probe_batch2_attention(
                    runner, held, arena, adapter, structure,
                    offsets_path=Path(os.environ['EMBER_GRAPH62_ATTENTION_OFFSETS']),
                    library_path=Path(os.environ['EMBER_GRAPH62_PACKET_LIBRARY']))
                _held.append(attention_owners)
            if os.environ.get('EMBER_GRAPH62_FULL_GRAPH') == '1':
                from experiments.graph62_current_full_probe import run_full_graph
                result['full_graph'], full_owners = run_full_graph(
                    runner, scope, held, arena, adapter, ops, structure,
                    registry, nodes, get_tp_group().ca_comm,
                    assets=Path(os.environ['EMBER_GRAPH62_ASSETS']),
                    graph_index=graph_index, operator_capture=capture)
                result['status'] = 'current-full-graph-output-validated'
                _held.append(full_owners)
            _held.append(held)
        if os.environ.get('EMBER_GRAPH25_CURRENT_PULL') == '1':
            from experiments.graph25_current_pull import lower_current_pull
            from experiments.graph63_current_operator_lowering import register_current_capture_records
            pull, pull_summary = lower_current_pull(
                runner, source_path=Path(os.environ['EMBER_GRAPH25_PULL_SOURCE']),
                scope=scope, arena=arena, adapter=adapter, ops=ops,
                structure=structure, comm=get_tp_group().ca_comm, graph_index=graph_index)
            pull_nodes = register_current_capture_records(
                pull, registry, expected_nodes=129, source='pull', graph_index=graph_index)
            result['current_pull'] = dict(pull_summary, functions=len(pull_nodes))
            _held.append((pull, pull_nodes))
            if os.environ.get('EMBER_GRAPH25_FULL_GRAPH') == '1':
                from experiments.graph25_current_full_probe import run_full_graph
                result['full_graph'], full_owners = run_full_graph(
                    runner, scope, held, arena, adapter, ops, structure,
                    registry, nodes, get_tp_group().ca_comm,
                    assets=Path(os.environ['EMBER_GRAPH62_ASSETS']), pull_nodes=pull_nodes,
                    graph_index=graph_index)
                result['status'] = 'current-full-graph-output-validated'
                _held.append(full_owners)

        _held.append((arena, capture, registry, nodes))
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        output.write_text(json.dumps(result, indent=2) + '\n')
