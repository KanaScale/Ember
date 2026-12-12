"""One GPU worker. Capture and restore are peers in the startup lifecycle."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import timedelta
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import time
import traceback

from .tp_contract import Lifecycle, TPConfig


def run(connection, rank, config, identity, rendezvous, early_cuda=None):
    import torch
    worker_threads = os.environ.get('EMBER_WORKER_CPU_THREADS')
    if worker_threads:
        torch.set_num_threads(int(worker_threads))
    service_threads = torch.get_num_threads()
    import torch.distributed as dist
    from .graph_manager import GraphManager
    from .kv_cache import CacheGeometry, PagedKVStore
    from .model_adapter import model_adapter
    from .persistence import prepare_foundry
    from .tp_collective import TPCollective

    lifecycle = Lifecycle()
    capture_observations = {"calls": 0}
    original_capture_begin = torch.cuda.CUDAGraph.capture_begin
    def observed_capture_begin(graph, *args, **kwargs):
        capture_observations["calls"] += 1
        if config.mode == "load":
            raise RuntimeError("CUDA capture is forbidden in the native LOAD lifecycle")
        return original_capture_begin(graph, *args, **kwargs)
    torch.cuda.CUDAGraph.capture_begin = observed_capture_begin
    stages = {}
    started = time.perf_counter()
    if early_cuda is not None and os.environ.get('EMBER_MODEL_META_PREWARM', '1') == '1':
        prewarm_started = time.perf_counter()
        with torch.device('meta'):
            torch.nn.Linear(4, 4)
            torch.nn.Embedding(4, 4)
        stages['model_meta_prewarm'] = time.perf_counter() - prewarm_started
    if early_cuda is not None:
        thread, state = early_cuda
        waiting = time.perf_counter()
        thread.join()
        stages['early_cuda_wait'] = time.perf_counter() - waiting
        if state.get('error') is not None:
            raise state['error']
        stages['early_cuda_init'] = state['finished'] - state['started']
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    stages['device_ready'] = time.perf_counter() - started
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=config.world_size, timeout=timedelta(seconds=config.timeout))
    group = dist.group.WORLD
    stages['process_group_ready'] = time.perf_counter() - started
    rank_archive = str(Path(config.archive) / f"rank_{rank}") if config.archive else None
    if config.uses_init_plan:
        from .restore_init import configure_runtime
        configure_runtime()
    stages["runtime"] = prepare_foundry(config.mode, rank_archive, config.base_addr, config.region_size)
    stages['foundry_ready'] = time.perf_counter() - started
    adapter = model_adapter(config, identity["model"])
    global_config = adapter.config
    stages['adapter_ready'] = time.perf_counter() - started
    bucket = 1 << (config.max_batch - 1).bit_length()
    dtype = getattr(torch, config.dtype)
    capacity = max(bucket, config.prefill_capacity)
    collective = TPCollective(group, capacity * global_config.hidden_size, dtype,
        fastpath=config.decode_fastpath,
        push_reduce=config.decode_fusion,
        borrow_reduce_output=config.borrow_reduce_output,
        prefill_borrow_reduce_output=(config.decode_fastpath and config.world_size == 4
            and config.dtype == 'bfloat16' and not config.decode_fusion),
        gather_capacity=(config.world_size * config.ep_local_batch * global_config.hidden_size
                         if config.ep_attention_dp
                         else bucket * config.world_size * 4 if config.decode_fastpath else 0),
        gather_dtype=torch.float32 if config.decode_fastpath else dtype)
    stages['collective_constructed'] = time.perf_counter() - started
    delayed_weights = config.uses_init_plan or config.overlap_weight_loading
    model = adapter.create_model(collective, dtype, deferred=delayed_weights)
    stages['model_created'] = time.perf_counter() - started
    if hasattr(model, 'startup_breakdown'):
        stages['model_build_breakdown'] = model.startup_breakdown
    weight_threads = os.environ.get('EMBER_WEIGHT_CPU_THREADS') if config.mode == 'load' else None
    if weight_threads:
        torch.set_num_threads(int(weight_threads))
    packed_weights = config.uses_init_plan and os.environ.get('EMBER_PACKED_WEIGHTS') == '1'
    def weight_shards():
        if packed_weights and config.mode == 'load':
            from .packed_weights import read_rank_weights
            return read_rank_weights(rank_archive, config.model, model, rank, config.world_size)
        return adapter.weight_shards(model, collective)
    startup_weights = None
    if config.overlap_weight_loading:
        from .weight_pipeline import WeightPipeline
        from .resource_runtime import workspace_scope
        startup_weights = WeightPipeline(model, weight_shards(), scope=workspace_scope())
        startup_weights.start()
        if (config.mode == 'load' and config.uses_init_plan
                and os.environ.get('EMBER_WEIGHT_TRANSFER_OVERLAP') == '1'):
            startup_weights.start_transfer(rank)
    geometry = CacheGeometry(global_config.num_hidden_layers, config.num_blocks, config.block_size,
                             model.config.num_key_value_heads, global_config.head_dim)
    from .workspace_plan import tp_workspace_plan
    from .capacity_plan import plan_kv_capacity
    from .kv_cache import kv_resource_specs
    workspace_plan = tp_workspace_plan(config, model.config,
        capability=torch.cuda.get_device_capability(), torch_version=torch.__version__)
    kv_capacity = plan_kv_capacity(workspace_plan, kv_resource_specs(geometry, config.dtype),
        base_blocks=config.num_blocks, max_batch=config.max_batch, max_context=config.max_context,
        block_size=config.block_size, automatic=config.auto_kv_capacity,
        virtual_capacity=bool(config.device_memory_budget_mib))
    geometry = replace(geometry, blocks=kv_capacity.blocks)
    if config.shared_blas_workspace:
        from .blas_workspace import compute_workspace_plan
        workspace_plan = compute_workspace_plan(workspace_plan)
    cache = PagedKVStore(geometry, device="cuda", dtype=dtype, elastic=config.elastic_kv,
                         foundry=config.mode in ('save', 'load'))
    activation_arena = None
    step_resources = None
    if config.activation_arena or config.operator_resources:
        from .activation_arena import ActivationArena
        from .resource_runtime import workspace_scope
        activation_arena = ActivationArena(model,capacity,workspace_scope(),
                                           operator_resources=config.operator_resources)
        from .step_resources import StepResources
        step_resources = StepResources(bucket,capacity,config.max_context,config.block_size,
                                        workspace_scope())
    lifecycle.advance("resources_ready")
    storage_stage = "model_storage_and_kv_ready" if delayed_weights else "weights_and_kv_ready"
    stages[storage_stage] = time.perf_counter() - started
    collective.prepare()
    if config.decode_reduce_norm:
        from .reduce_norm import ReduceNorm
        collective.reduce_norm = ReduceNorm(group, bucket, global_config.hidden_size)
    lifecycle.advance("communication_ready")
    stages["communication_ready"] = time.perf_counter() - started
    compatibility = {
        **identity, "rank": rank, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "collective": collective.algorithm, "kv_geometry": asdict(geometry),
        "kv_capacity": kv_capacity.description(),
    }
    if config.attention == "flashinfer":
        import importlib.metadata
        compatibility["flashinfer"] = importlib.metadata.version("flashinfer-python")
    stages['compatibility_ready'] = time.perf_counter() - started
    from .execution_plan import DecodeExecutionPlan
    from .execution_backend import bind_initialization
    input_staging = config.decode_fastpath or (config.ep_attention_dp and
        os.environ.get('EMBER_EP_INPUT_STAGING', '0') == '1')
    execution = DecodeExecutionPlan(model, cache, max_context=config.max_context,
        attention_backend=config.attention, input_staging=input_staging,
        native_decode=config.decode_fusion, resource_providers=(collective,),
        workspace_prefill=bool(config.prefill_chunk_size), workspace_config=config,
        workspace_plan=workspace_plan, activation_arena=activation_arena,step_resources=step_resources,
        reuse_attention_plan=config.ep_attention_dp and os.environ.get('EMBER_EP_PLAN_REUSE', '0') == '1')
    stages['execution_ready'] = time.perf_counter() - started
    graphs = GraphManager(model, cache,
                            max_batch=config.ep_local_batch if config.ep_attention_dp else config.max_batch,
                            max_context=config.max_context,
                            mode=config.mode, archive=rank_archive, attention_backend=config.attention,
                            profile=False, input_staging=input_staging,
                            native_decode=config.decode_fusion, execution=execution,
                            init_plan=bind_initialization(config, cache, collective))
    graphs.capture_stream = collective.stream
    stages['graph_manager_ready'] = time.perf_counter() - started
    if config.shared_blas_workspace:
        from .blas_workspace import BlasWorkspace
        execution.blas_workspace = BlasWorkspace(execution.workspace('blas.float'),collective.stream)
        execution.resource_providers += (execution.blas_workspace,)
    dist.barrier(group)
    stages['pregraph_barrier_ready'] = time.perf_counter() - started
    weights = None
    if config.uses_init_plan:
        weights = startup_weights
        if weights is None:
            from .weight_pipeline import WeightPipeline
            from .resource_runtime import workspace_scope
            weights = WeightPipeline(model, weight_shards(),scope=workspace_scope())
    if startup_weights is not None and not config.uses_init_plan:
        startup_weights.consume()
        stages['weight_data_ready'] = time.perf_counter() - started
        stages['weight_pipeline'] = dict(startup_weights.metrics)
    def create_prefill():
        from .execution_plan import PrefillExecutionPlan
        prefill_workspace = (execution.workspace('prefill.float')
                             if config.prefill_chunk_size and config.attention == 'flashinfer' else None)
        overlap = None
        if config.prefill_decode_overlap:
            from .prefill_overlap import PrefillOverlap
            overlap = PrefillOverlap(model, collective, activation_arena, config, bucket, capacity)
        prefill = PrefillExecutionPlan(model, cache, overlap.stream if overlap else collective.stream, config, rank,
                                      workspace=overlap.workspace if overlap else prefill_workspace,
                                      step_resources=overlap.step if overlap else step_resources,
                                      collective=overlap.collective if overlap else collective)
        if overlap is not None:
            prefill.output_scope = overlap.execution_scope
        return prefill,overlap,prefill_workspace

    prefill = None
    if config.prefill_graphs:
        from .prefill_graphs import PrefillGraphs
        prefill,overlap,prefill_workspace = create_prefill()
        prefill.graphs = PrefillGraphs(prefill,overlap,config.mode)
        graphs.prefill_graphs = prefill.graphs
        execution.resource_providers += (prefill.graphs,)
    stages['prefill_graphs_ready'] = time.perf_counter() - started
    prefill_init_plan = (config.uses_init_plan and not config.decode_fusion and config.prefill_graphs
                         and os.environ.get('EMBER_PREFILL_INIT_PLAN') == '1')
    def warm_prefill_startup(*, before_capture=False):
        from .scheduler import ChunkPlan
        saved_graphs = prefill.graphs
        if before_capture:
            prefill.graphs = None  # The eager diagnostic runs before these graphs are captured.
        try:
            count = min(2, config.block_size, config.prefill_chunk_size)
            prefill(ChunkPlan("warmup", 0, (1,) * count, tuple(range(count)), (), True), (0,))
            if config.device_memory_budget_mib:
                warm_chunks,warm_tables,next_page = [],[],0
                for i in range(config.max_batch):
                    count = min(config.max_context,capacity//config.max_batch+(i<capacity%config.max_batch))
                    pages = tuple(range(next_page,next_page+(count+config.block_size-1)//config.block_size))
                    slots = tuple(range(next_page*config.block_size,next_page*config.block_size+count))
                    warm_chunks.append(ChunkPlan(str(i),0,(1,)*count,slots,(),True))
                    warm_tables.append(pages);next_page += len(pages)
                with torch.cuda.stream(collective.stream), cache.virtual.diagnostic_blocks(range(next_page)):
                    prefill.batch(warm_chunks,warm_tables)
            collective.stream.synchronize()
        finally:
            prefill.graphs = saved_graphs
    if prefill_init_plan and config.mode == 'save':
        graphs.prefill_startup_warmup = lambda: warm_prefill_startup(before_capture=True)
    stages['before_materialize'] = time.perf_counter() - started
    graphs.materialize(compatibility, weight_pipeline=weights)
    if weight_threads:
        torch.set_num_threads(service_threads)
    if packed_weights and config.mode == 'save':
        from .packed_weights import write_rank_weights
        stage = time.perf_counter()
        stages['packed_weights'] = write_rank_weights(rank_archive, config.model, model,
            adapter.weight_shards(model, collective), rank, config.world_size)
        stages['packed_weights']['seconds'] = time.perf_counter() - stage
    if config.decode_reduce_norm:
        collective.reset_for_restore()
    if config.uses_init_plan:
        stages['weight_data_ready'] = time.perf_counter() - started
        stages['weight_pipeline'] = dict(weights.metrics)
    if prefill is None:
        prefill,overlap,prefill_workspace = create_prefill()
    if prefill_init_plan and config.mode == 'load':
        # InitPlan restores driver allocations, not the FlashInfer wrapper's
        # current-process backend selection required by WorkerPreparation.
        stage = time.perf_counter()
        count = min(2, config.block_size, config.prefill_chunk_size)
        prefill.attention.plan(past_slots=(), write_slots=tuple(range(count)), blocks=(0,),
            page_size=config.block_size, num_qo_heads=model.config.num_attention_heads,
            num_kv_heads=model.config.num_key_value_heads, head_dim=model.config.head_dim,
            dtype=cache.key.dtype)
        stages['prefill_plan_bind'] = time.perf_counter() - stage

    chunk_calls = 0
    prefill_batches = 0
    prefill_tokens = 0
    if config.prefill_chunk_size and not prefill_init_plan:
        warm_prefill_startup()
    stages['prefill_warmup_forward_calls'] = (0 if prefill_init_plan and config.mode == 'load'
                                              else int(bool(config.prefill_chunk_size))
                                              + int(bool(config.device_memory_budget_mib)))
    preparation = None
    if config.worker_prepare_overlap:
        from .worker_preparation import WorkerPreparation
        preparation = WorkerPreparation(prefill, graphs)
    stages["prefill_ready"] = time.perf_counter() - started
    torch.cuda.synchronize()
    dist.barrier(group)
    execution.resources.publish_ready()
    lifecycle.advance("graphs_ready")
    if config.mode == "load" and graphs.capture_calls:
        raise RuntimeError("LOAD must never capture or fall back")
    stages["graphs_ready"] = time.perf_counter() - started
    budget_snapshot = None
    if config.device_memory_budget_mib:
        free,total = torch.cuda.mem_get_info()
        budget_snapshot = {'total_bytes':total,'device_used_bytes':total-free,
                           'kv_resident_bytes':cache.virtual.report()['resident_bytes']}
    connection.send({"rank": rank, "state": lifecycle.state, "capture_calls": graphs.capture_calls,
                     "budget_snapshot": budget_snapshot,
                     "cuda_capture_calls": capture_observations["calls"],
                     "stages": stages, "graph_materialize": graphs.materialize_seconds,
                     "collective": collective.algorithm, "compatibility": compatibility,
                     "pointers": collective.pointers(), "kv_capacity": kv_capacity.description(),
                     "resource_memory": execution.memory_report(),
                     "kv_residency": cache.virtual.plan.description() if cache.virtual is not None else None,
                     "activation_arena": activation_arena.report() if activation_arena is not None else None})
    command = connection.recv()
    if command.get('op') != 'commit_ready':
        raise RuntimeError("expected full-group readiness commit")
    host_cpu = command['host_cpu']
    if host_cpu is not None:
        os.sched_setaffinity(0,{host_cpu})
    dist.barrier(group)
    lifecycle.advance("ready")
    from .worker_pipeline import WorkerPipeline
    pipeline = WorkerPipeline(torch.cuda.Event())
    # Create the event before serving; it is process-local, outside graphs.
    pipeline.event.record(collective.stream)
    pipeline.event.synchronize()
    token_relay = None
    if config.decode_fastpath or config.ep_decode_relay:
        from .token_relay import TokenRelay
        token_relay = TokenRelay(config.world_size * config.ep_local_batch
                                 if config.ep_decode_relay else config.max_batch, rank,
                                 local_slot=rank * config.ep_local_batch
                                 if config.ep_decode_relay else None)
    prefill_async_submissions = decode_async_submissions = 0
    prefill_sample_submissions = 0
    overlapped_iterations = joined_async_submissions = 0
    mixed_forward_batches = mixed_forward_decode_rows = 0
    connection.send({"rank": rank, "state": lifecycle.state, "host_cpu":host_cpu})
    def reply(payload):
        connection.send({**payload, 'completed': completed})
    while True:
        command = connection.recv()
        prepared_decode,prepared_prefill = (preparation.prepare(command,pipeline)
            if preparation is not None else (None,None))
        # Drain before VMM updates, attention.plan, shared input/workspace
        # writes, diagnostics, or teardown. Only DMA-safe host input and an
        # inactive prefill planning slot may be prepared before this boundary.
        pipeline.drain()
        completed = token_relay.collect() if token_relay is not None else {}
        if command["op"] == "close":
            torch.cuda.synchronize()
            dist.barrier(group)
            lifecycle.advance("drained")
            # Diagnostics retain a local GraphEntry reference between commands.
            # Clearing the dictionary alone would leave its graph alive while
            # collective storage is released. Drop every graph owner explicitly.
            graphs.close_prefill()
            prefill.attention = None
            prefill_workspace = None
            if preparation is not None:
                preparation.close()
            prepared_decode = prepared_prefill = None
            if overlap is not None:
                overlap.close()
            graphs.close()
            cache.close()
            collective.close()
            dist.destroy_process_group()
            lifecycle.advance("closed")
            reply({"state": lifecycle.state, "rank": rank})
            return
        if command.get('kv_residency') is not None:
            with torch.cuda.stream(collective.stream):
                cache.virtual.update(command['kv_residency'])
        if command['op'] in ('kv_residency', 'kv_trim', 'kv_memory'):
            collective.stream.synchronize()
            free, total = torch.cuda.mem_get_info()
            reply({'rank': rank, 'kv_residency': cache.virtual.report() if cache.virtual is not None else None,
                             'device_used': total-free, 'memory': execution.memory_report()})
            continue
        if command["op"] == "execute":
            ticket = command.get('ticket')
            if ticket is not None:
                reply({'queued': True})
            with torch.cuda.stream(collective.stream):
                samples = graphs.execute(command["plan"], use_graph=config.mode != "eager",
                    sample=config.ep_attention_dp or rank == 0,
                    token_relay=token_relay if ticket is not None else None, ticket=ticket,
                    prepared=prepared_decode)
                if ticket is not None:
                    pipeline.submit(collective.stream)
                    decode_async_submissions += 1
            if ticket is None:
                reply({"samples": samples})
        elif command['op'] == 'flush':
            reply({})
        elif command["op"] == "prefill":
            logits = prefill(command["chunk"], command["blocks"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    token = (logits if prefill.greedy_output else logits.argmax()).item()
                else:
                    collective.stream.synchronize()
                    token = None
            chunk_calls += 1
            reply({"token": token})
        elif command["op"] == "prefill_batch":
            chunks = command["chunks"]
            prefill_ticket = command.get('prefill_ticket')
            deferred = prefill_ticket is not None or not any(c.sample for c in chunks)
            joint = 'decode_plan' in command
            if deferred:
                # Accept this ordered command before launching its forward.
                # The coordinator can prepare/send one successor while this
                # worker submits kernels and the GPU executes them.
                reply({"samples": {}, "queued": True})
            with torch.cuda.stream(collective.stream):
                cache.copy_pages(command["copies"])
                if joint:
                    overlap.arm()
                    graphs.execute(command['decode_plan'], use_graph=config.mode != 'eager', sample=rank == 0,
                                   token_relay=token_relay, ticket=command['ticket'],prepared=prepared_decode)
                    decode_async_submissions += 1
                    overlapped_iterations += 1
            mixed_decode = command.get('mixed_decode')
            logits = prefill.batch(chunks, command["block_tables"],prepared=prepared_prefill,
                                   token_relay=token_relay, mixed_decode=mixed_decode)
            with torch.cuda.stream(collective.stream):
                if prefill_ticket is not None:
                    ids = logits if prefill.greedy_output else logits.argmax(dim=-1)
                    token_relay.capture_rows(ids, tuple(c.request_id for c in chunks if c.sample),
                        prefill_ticket, offset=len(command['decode_plan'].tasks) if joint else 0)
                    prefill_sample_submissions += 1
                if deferred or joint:
                    pipeline.submit(collective.stream)
                if deferred:
                    prefill_async_submissions += 1
                    joined_async_submissions += int(joint)
                    samples = {}
                elif logits is not None and rank == 0:
                    ids = (logits if prefill.greedy_output else logits.argmax(dim=-1)).cpu().tolist()
                    samples = dict(zip((c.request_id for c in chunks if c.sample), ids))
                else:
                    collective.stream.synchronize()
                    samples = {}
            mixed_rows = len(mixed_decode.tasks) if mixed_decode is not None else 0
            mixed_forward_batches += int(mixed_rows > 0)
            mixed_forward_decode_rows += mixed_rows
            chunk_calls += len(chunks) - mixed_rows
            prefill_batches += 1
            prefill_tokens += sum(len(c.token_ids) for c in chunks) - mixed_rows
            if not deferred:
                reply({"samples": samples, "queued": joint})
        elif command["op"] == "prefill_numerics":
            from experiments.native_tp_prefill_numerics import check
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(check(model, cache, prefill, collective, command["tokens"],
                                      graphs, command.get("forced"), command.get("dump")))
        elif command["op"] == "diagnose_decode":
            from experiments.decode_diagnosis import worker_diagnosis
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(worker_diagnosis(command, rank, graphs, cache, collective, prefill))
        elif command["op"] == "resource_audit":
            from experiments.native_tp_resource_check import audit_worker
            reply(audit_worker(graphs, prefill, poison=command.get('poison', False)))
        elif command["op"] == "stats":
            reply({"rank": rank, "state": lifecycle.state,
                             "capture_calls": graphs.capture_calls,
                             "cuda_capture_calls": capture_observations["calls"],
                             "graph_replay_buckets": graphs.graph_replay_buckets,
                             "decode_plan_reuses": execution.plan_reuses,
                             "eager_batch_sizes": graphs.eager_batch_sizes,
                             "chunk_prefill_calls": chunk_calls,
                             "prefill_batch_calls": prefill_batches,
                             "prefill_tokens": prefill_tokens,
                             "overlapped_iterations": overlapped_iterations,
                             "joined_async_submissions": joined_async_submissions,
                             "mixed_forward_batches": mixed_forward_batches,
                             "mixed_forward_decode_rows": mixed_forward_decode_rows,
                             "prefill_graphs": prefill.graphs.report() if prefill.graphs is not None else None,
                             "worker_preparation": dict(preparation.stats) if preparation is not None else None,
                             "prefill_async_submissions": prefill_async_submissions,
                             "prefill_sample_submissions": prefill_sample_submissions,
                             "decode_async_submissions": decode_async_submissions,
                             "command_completion_fences": pipeline.fences,
                             "device_token_copies": token_relay.copied_tokens if token_relay is not None else 0,
                             "device_token_copy_segments": token_relay.copy_segments if token_relay is not None else 0,
                             "allocated_bytes": torch.cuda.memory_allocated(),
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "kv_residency": cache.virtual.report() if cache.virtual is not None else None,
                             "lifecycle": lifecycle.history})
        elif command["op"] == "validate":
            import hashlib
            from .scheduler import StepPlan, TokenTask
            checks = []
            with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
                    range((bucket + geometry.block_size - 1) // geometry.block_size)):
                for size, entry in graphs.entries.items():
                    # Idle-only validation owns and clears the entire KV store.
                    if size > geometry.total_slots:
                        raise ValueError("diagnostic bucket exceeds KV capacity")
                    plan = StepPlan(tuple(TokenTask(str(row), row + 1, 0, row,
                                                   (row,), 1, True) for row in range(size)))
                    graphs._fill(entry, plan)
                    entry.output.fill_(-1 if execution.greedy_output else float("nan"))
                    entry.graph.replay()
                    actual = entry.output.clone()
                    expected = graphs._forward(entry, logits_required=True)
                    if execution.greedy_output:
                        expected = expected.argmax(dim=-1)
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(actual).all()):
                        raise AssertionError("graph did not overwrite finite logits")
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    checks.append({"batch": size, "max_absolute_error": (actual-expected).abs().max().item(),
                                   ('token_ids_sha256' if execution.greedy_output else 'logits_sha256'): hashlib.sha256(
                                       actual.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()})
                cache.zero()
                torch.cuda.synchronize()
            reply({"rank": rank, "graphs": checks})
        elif command["op"] == "teacher":
            from .scheduler import StepPlan, TokenTask
            if len(command["tokens"]) + config.block_size > geometry.total_slots:
                raise ValueError("diagnostic context exceeds KV storage")
            entry = graphs.entries[1]
            with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
                    range(1 + (len(command['tokens']) + geometry.block_size - 1) // geometry.block_size)):
                cache.zero()
                chunk_size = command.get("chunk_size", 0)
                if chunk_size:
                    from .scheduler import ChunkPlan
                    tokens = command["tokens"]
                    slots = tuple(range(config.block_size, config.block_size + len(tokens)))
                    blocks = tuple(range(1, 1 + (len(tokens) + config.block_size - 1) // config.block_size))
                    for start in range(0, len(tokens), chunk_size):
                        end = min(start + chunk_size, len(tokens))
                        output = prefill(ChunkPlan("teacher", start, tuple(tokens[start:end]),
                            slots[start:end], slots[:start], end == len(tokens)), blocks, logits_required=True)
                        collective.stream.synchronize()
                    output = output.unsqueeze(0)
                else:
                    for position, token in enumerate(command["tokens"]):
                        slots = tuple(range(config.block_size, config.block_size + position + 1))
                        plan = StepPlan((TokenTask("teacher", token, position, slots[-1], slots, position + 1, False),))
                        graphs._fill(entry, plan)
                        if config.mode == "eager" or execution.greedy_output:
                            output = graphs._forward(entry, logits_required=True)
                        else:
                            entry.graph.replay()
                            output = entry.output
                logits = output[0].float().cpu().tolist()
                cache.zero()
                torch.cuda.synchronize()
            reply({"rank": rank, "logits": logits})
        else:
            raise ValueError("unknown worker operation")


def main():
    # Workers must not outlive a crashed/timed-out coordinator (Linux GPU host).
    import ctypes
    parent = int(os.environ["EMBER_TP_PARENT"])
    if os.name != "posix" or ctypes.CDLL(None).prctl(1, 15, 0, 0, 0) != 0:
        raise RuntimeError("TP workers require Linux parent-death supervision")
    if os.getppid() != parent:
        raise RuntimeError("coordinator exited before worker initialization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args()
    early_cuda = None
    if os.environ.get('EMBER_EARLY_CUDA_INIT', '1') == '1':
        from threading import Thread
        state = {}
        def initialize_driver():
            state['started'] = time.perf_counter()
            try:
                driver = ctypes.CDLL('libcuda.so.1')
                driver.cuInit.argtypes = (ctypes.c_uint,)
                driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
                driver.cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
                driver.cuDevicePrimaryCtxRelease.argtypes = (ctypes.c_int,)
                device = ctypes.c_int()
                context = ctypes.c_void_p()
                code = driver.cuInit(0)
                if code:
                    raise RuntimeError(f'early CUDA driver initialization failed: {code}')
                code = driver.cuDeviceGet(ctypes.byref(device), args.rank)
                if code:
                    raise RuntimeError(f'early CUDA driver device lookup failed: {code}')
                code = driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), device.value)
                if code:
                    raise RuntimeError(f'early CUDA primary context failed: {code}')
                state['driver'], state['device'] = driver, device.value
            except BaseException as error:
                state['error'] = error
            finally:
                state['finished'] = time.perf_counter()
        thread = Thread(target=initialize_driver, name='ember-cuda-driver-init')
        thread.start()
        early_cuda = (thread, state)
    connection = Connection(args.control_fd)
    connection.send({"rank": args.rank, "pid": os.getpid()})
    try:
        request = connection.recv()
        run(connection, args.rank, TPConfig(**request["config"]), request["identity"], request["rendezvous"], early_cuda)
    except BaseException:
        message = traceback.format_exc()
        try:
            connection.send({"error": message, "rank": args.rank})
        finally:
            print(message, flush=True)
        raise
    finally:
        connection.close()
        if early_cuda is not None:
            thread, state = early_cuda
            thread.join()
            if 'driver' in state:
                state['driver'].cuDevicePrimaryCtxRelease(state['device'])


if __name__ == "__main__":
    main()
