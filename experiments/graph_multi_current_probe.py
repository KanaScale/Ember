"""Disposable shared-rank preparation for selected current native graphs."""
import json
import os
from pathlib import Path
import time
from contextlib import ExitStack

_held = []


def run(runner, parallel):
    import faulthandler
    import sys
    import torch
    from foundry import ops
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from ember.binding_identity import BindingScope
    from ember.graph63_activation_layout import materialize_graph63_activations
    from ember.kernel_registry import KernelRegistry
    from ember.representative_graph_source import read_representative_graph
    from ember.resource_manifest import ResourceCatalog, StorageSpec
    from experiments.graph63_current_native_probe import _ProbeVmmLease, _begin_current_layout
    from experiments.graph63_current_full_graph import ProbeOwner, _AddressProvider
    from experiments.graph63_current_operator_lowering import (
        lower_graph63_operators, register_current_operator_capture, register_current_capture_records)
    from experiments.graph25_current_pull import lower_current_pull
    from experiments.graph25_current_full_probe import run_full_graph
    from experiments.graph62_shape2_plan import probe_batch2_plan

    root = Path(os.environ['EMBER_GRAPH63_PROBE_DIR'])
    assets = Path(os.environ['EMBER_GRAPH62_ASSETS'])
    layout = Path(os.environ['EMBER_GRAPH63_SHARED_LAYOUT']).read_bytes()
    scope = BindingScope(parallel.tp_rank, 4, get_tp_group().ca_comm.group.group_name,
                         root.name, torch.cuda.current_device(), 'disposable-worker', 'qwen3-shared-64-39')
    result = dict(rank=scope.rank, status='started', graphs=[], switches=[])
    # The previously qualified disposable timing mode skips repeated Python
    # section scans. Structural production, native parsing and output checks stay.
    unchecked = os.environ.get('EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS') == '1'
    result['section_live_checks_skipped'] = unchecked
    result['grouped_preparation'] = os.environ.get('EMBER_CURRENT_PREP_BATCH') == '1'
    if unchecked:
        from ember.current_v2_sections import ValidatedCurrentV2Sections
        ValidatedCurrentV2Sections.require_live = lambda self: None
    crash_log = (root / f'rank-{scope.rank}-fault.log').open('w')
    faulthandler.enable(file=crash_log, all_threads=True)
    def stage(name):
        result['stage'] = name
        (root / f'rank-{scope.rank}-progress.json').write_text(json.dumps(result, indent=2)+'\n')
        print(f'[Ember rank {scope.rank}] shared: {name}', flush=True)
    source_stack = ExitStack()
    prefetch = None
    try:
        indices = tuple(int(x) for x in os.environ.get('EMBER_CURRENT_GRAPH_INDICES', '0,25').split(','))
        if not indices or len(set(indices)) != len(indices) or any(i not in range(64) for i in indices):
            raise ValueError('invalid current graph set')
        source_mode = os.environ.get('EMBER_CURRENT_SOURCE_PREPARATION', 'off')
        if source_mode not in ('off', 'serial', 'overlap', 'early'):
            raise ValueError('invalid source preparation mode')
        if source_mode == 'early':
            from experiments.current_source_prefetch import take_early_source_preparation
            prefetch = take_early_source_preparation(assets, indices)
            source_stack.callback(prefetch.__exit__, None, None, None)
        elif source_mode != 'off':
            from experiments.current_source_prefetch import CurrentSourcePrefetch
            prefetch = source_stack.enter_context(CurrentSourcePrefetch(
                assets, indices, background=source_mode == 'overlap'))
        sys.path.insert(0, os.environ['EMBER_GRAPH63_ADAPTER_DIR'])
        import ember_gemm_resource_view as adapter
        state, before, after = _begin_current_layout(runner, ops)
        arena = materialize_graph63_activations(layout, scope=scope,
                    lease=_ProbeVmmLease(scope, runner, state), ops=ops)
        from experiments.current_operand_prefetch import (
            admit_current_operand_preparation, close_current_operand_preparation)
        operands = admit_current_operand_preparation(runner.model, scope, arena)
        if operands is not None:
            source_stack.callback(close_current_operand_preparation)
            result['operand_preparation'] = operands.metrics
        registry = KernelRegistry(scope)
        held = runner.prepare_graph63_first_plan(binding_scope=scope, no_active_work=lambda: None)
        static = runner.graph63_static_decode_runner
        output = static.buffers.next_token_logits_buffer[:64]
        owner = ProbeOwner(scope, arena, output, output.data_ptr(), torch.cuda.Event(), 64)
        catalog = ResourceCatalog(scope).materialize(
            (StorageSpec('output.logits', 607744 * 64, 'float32', alignment=16),),
            _AddressProvider(scope, {'output.logits': (output.data_ptr(), 607744 * 64, owner)}))
        graphs = {}
        golden = {}
        validate_output = os.environ.get('EMBER_CURRENT_DEFER_OUTPUT_VALIDATION') != '1'
        result['startup_output_validation'] = validate_output
        all_allocations = os.environ.get('EMBER_CURRENT_PREP_ALL_GRAPHS') == '1'
        result['shared_allocation_preparation'] = all_allocations
        with ExitStack() as shared_allocation:
            binary_catalog = None
            if os.environ.get('EMBER_CURRENT_BINARY_CATALOG') == '1':
                from ember.current_binary_catalog import current_binary_catalog
                binary_catalog = shared_allocation.enter_context(current_binary_catalog(scope))
            if all_allocations:
                if os.environ.get('EMBER_CURRENT_PREP_BATCH') != '1':
                    raise ValueError('all-graph allocation phase requires grouped preparation')
                from experiments.current_preparation_epoch import allocation_preparation_batch
                from foundry.integration.sglang import runtime
                shared_allocation.enter_context(allocation_preparation_batch(runtime))
            for index in indices:
                stage(f'build graph {index}')
                graph_start = time.monotonic()
                profiler = None
                if scope.rank == 0 and str(index) == os.environ.get('EMBER_PROFILE_GRAPH_INDEX'):
                    import cProfile
                    profiler = cProfile.Profile()
                    profiler.enable()
                with ExitStack() as validation_batch, ExitStack() as allocation_batch:
                    prefetched = (validation_batch.enter_context(prefetch.graph(index))
                                  if prefetch is not None else None)
                    if os.environ.get('EMBER_CURRENT_PREP_BATCH') == '1':
                        from ember.owner_validation import owner_validation_batch
                        from experiments.current_preparation_epoch import allocation_preparation_batch
                        from foundry.integration.sglang import runtime
                        validation_batch.enter_context(owner_validation_batch())
                        if not all_allocations:
                            allocation_batch.enter_context(allocation_preparation_batch(runtime))
                    bs = 64 - index
                    structure = prefetched.structure if prefetched is not None else read_representative_graph(
                        assets / f'graph_{index}_FULL_t{bs}_r{bs}_UX_pcN.cugraph', representative_rank=0)
                    from experiments.current_graph_sources import qualification, verify_source
                    q = qualification(index)
                    if q: verify_source(index, assets / f'graph_{index}_FULL_t{bs}_r{bs}_UX_pcN.cugraph')
                    expected_operator_nodes = q['counts']['operator'] if q else 705
                    capture = lower_graph63_operators(runner.model,
                        recipe_path=assets / f'ember-gemm-calls-{index}.json',
                        missing_recipe_path=assets / f'semantic-recipe-{index}.json',
                        layout_bytes=layout, arena=arena, scope=scope, adapter=adapter,
                        ops=ops, structure=structure, graph_index=index, expected_nodes=expected_operator_nodes)
                    nodes = register_current_operator_capture(capture, registry, graph_index=index)
                    operators_done = time.monotonic()
                    plan = probe_batch2_plan(runner, held, batch_size=bs) if bs != 1 else {'batch_size': 1, 'source': 'shared_first_plan'}
                    pull, pull_nodes, receipt = None, (), {'nodes': 0}
                    if index <= 25:
                        pull, receipt = lower_current_pull(runner,
                            source_path=assets / f'pull-offsets-{index}.json', scope=scope,
                            arena=arena, adapter=adapter, ops=ops, structure=structure,
                            comm=get_tp_group().ca_comm, graph_index=index)
                        pull_nodes = register_current_capture_records(pull, registry,
                            expected_nodes=129, source='pull', graph_index=index)
                    resources_done = time.monotonic()
                    full, owners = run_full_graph(runner, scope, held, arena, adapter, ops,
                        structure, registry, nodes, get_tp_group().ca_comm, assets=assets,
                        graph_index=index, pull_nodes=pull_nodes, shared_resources=(owner, catalog),
                        operator_capture=capture, before_native_build=allocation_batch.close,
                        validate_output=validate_output)
                    if profiler is not None:
                        profiler.disable()
                        profiler.dump_stats(str(root / f'graph-{index}-rank-0.pstats'))
                    result['graphs'].append(dict(batch_size=bs, full_graph=full, plan=plan, pull=receipt,
                        diagnostic_seconds=dict(operators=operators_done-graph_start,
                            plan_and_communication=resources_done-operators_done,
                            remaining_lowering_build_and_output=time.monotonic()-resources_done)))
                    graphs[bs] = owners
                    if validate_output:
                        golden[bs] = static.buffers.next_token_logits_buffer[:bs].detach().clone()
                    _held.append((capture, nodes, pull, pull_nodes, owners))
        if binary_catalog is not None:
            result['binary_catalog'] = {key: binary_catalog[key] for key in ('lookups', 'copies')}
        # Both graphs and their current resources remain live while alternating.
        switches = tuple(int(x) for x in os.environ.get('EMBER_CURRENT_SWITCH_BATCHES', '64,39,64,39').split(','))
        if not validate_output:
            switches = ()
        for turn, bs in enumerate(switches):
            stage(f'switch {turn} batch {bs} prepare')
            owners = graphs[bs]
            for name, value in (('input_ids', 1), ('positions', 0), ('req_pool_indices', 0),
                                ('seq_lens', 1), ('out_cache_loc', 0)):
                getattr(static.buffers, name)[:bs].fill_(value)
            static.buffers.seq_lens_cpu[:bs].fill_(1)
            runner.req_to_token_pool.req_to_token[0, 0] = 0
            batch, backend, _ = static.capture_prepare(bs, num_tokens=bs)
            with forward_context(ForwardContext(attn_backend=backend), forward_batch=batch):
                backend.init_forward_metadata_out_graph(batch, in_capture=False)
                stage(f'switch {turn} batch {bs} owner check')
                owners[8].require_live()
                stage(f'switch {turn} batch {bs} owner checked')
                slot = static.buffers.next_token_logits_buffer[:bs]
                slot.fill_(float('nan'))
                stage(f'switch {turn} batch {bs} replay')
                owners[10].replay()
                torch.cuda.synchronize()
                stage(f'switch {turn} batch {bs} replay completed')
                actual = slot.detach().clone()
                stage(f'switch {turn} batch {bs} eager')
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                eager = runner.model(batch.input_ids, batch.positions, batch)
                torch.cuda.synchronize()
                reference = eager.next_token_logits.detach().clone()
            matched = bool(torch.isfinite(actual).all().item() and
                           torch.allclose(actual, reference, atol=.05, rtol=.005))
            receipt = dict(batch_size=bs, allclose=matched,
                max_abs_error=float((actual.float()-reference.float()).abs().max().item()),
                versus_first_validated_max_error=float((actual.float()-golden[bs].float()).abs().max().item()))
            result['switches'].append(receipt)
            if not matched:
                raise ValueError(f'shared graph switch output failed: {receipt}')
        if runner.graph63_decode_capture_calls != 0:
            raise ValueError('shared graph path invoked full capture')
        result.update(status='shared-current-graphs-output-validated', full_model_capture_calls=0,
            shared_arena=True, shared_catalog=all(i <= 25 for i in indices),
            shared_output_storage=True, shared_registry=True,
            registered_pull_rows=get_tp_group().ca_comm._num_registered_rows)
        if not validate_output:
            result['status'] = 'shared-current-graphs-built-output-deferred'
        _held.append((arena, registry, held, catalog, owner, graphs))
        if os.environ.get('EMBER_CURRENT_SHARED_PERFORMANCE') == '1':
            from experiments.graph_multi_sharedpath_bridge import publish_current
            bridge = publish_current(runner, static, graphs, tuple(_held))
            _held.append(bridge)
            result['serving_graph_batches'] = bridge.capture_bs
        elif os.environ.get('EMBER_MULTI_CURRENT_SERVING') == '1':
            from experiments.graph_multi_current_serving import publish_current_graphs
            bridge = publish_current_graphs(runner, static, graphs, tuple(_held), root, scope.rank)
            _held.append(bridge)
            result['serving_graph_batches'] = bridge.capture_bs
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        source_stack.close()
        if prefetch is not None:
            result['source_preparation'] = dict(prefetch.metrics)
        faulthandler.disable()
        crash_log.close()
        (root / f'rank-{scope.rank}.json').write_text(json.dumps(result, indent=2)+'\n')
