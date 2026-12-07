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


def run(connection, rank, config, identity, rendezvous):
    import torch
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
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=config.world_size, timeout=timedelta(seconds=config.timeout))
    group = dist.group.WORLD
    rank_archive = str(Path(config.archive) / f"rank_{rank}") if config.archive else None
    if config.uses_init_plan:
        from .restore_init import configure_runtime
        configure_runtime()
    stages["runtime"] = prepare_foundry(config.mode, rank_archive, config.base_addr, config.region_size)
    adapter = model_adapter(config, identity["model"])
    global_config = adapter.config
    bucket = 1 << (config.max_batch - 1).bit_length()
    dtype = getattr(torch, config.dtype)
    capacity = max(bucket, config.max_batch + config.prefill_chunk_size)
    collective = TPCollective(group, capacity * global_config.hidden_size, dtype,
        fastpath=config.decode_fastpath,
        push_reduce=config.decode_fusion,
        borrow_reduce_output=config.borrow_reduce_output,
        prefill_borrow_reduce_output=(config.decode_fastpath and config.world_size == 4
            and config.dtype == 'bfloat16' and not config.decode_fusion),
        gather_capacity=bucket * config.world_size * 4 if config.decode_fastpath else 0,
        gather_dtype=torch.float32 if config.decode_fastpath else dtype)
    delayed_weights = config.uses_init_plan
    model = adapter.create_model(collective, dtype, deferred=delayed_weights)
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
    from .execution_plan import DecodeExecutionPlan
    from .execution_backend import bind_initialization
    execution = DecodeExecutionPlan(model, cache, max_context=config.max_context,
        attention_backend=config.attention, input_staging=config.decode_fastpath,
        native_decode=config.decode_fusion, resource_providers=(collective,),
        workspace_prefill=bool(config.prefill_chunk_size), workspace_config=config,
        workspace_plan=workspace_plan, activation_arena=activation_arena,step_resources=step_resources)
    graphs = GraphManager(model, cache, max_batch=config.max_batch, max_context=config.max_context,
                            mode=config.mode, archive=rank_archive, attention_backend=config.attention,
                            profile=False, input_staging=config.decode_fastpath,
                            native_decode=config.decode_fusion, execution=execution,
                            init_plan=bind_initialization(config, cache, collective))
    graphs.capture_stream = collective.stream
    if config.shared_blas_workspace:
        from .blas_workspace import BlasWorkspace
        execution.blas_workspace = BlasWorkspace(execution.workspace('blas.float'),collective.stream)
        execution.resource_providers += (execution.blas_workspace,)
    dist.barrier(group)
    weights = None
    if config.uses_init_plan:
        from .weight_pipeline import WeightPipeline
        from .resource_runtime import workspace_scope
        weights = WeightPipeline(model, adapter.weight_shards(model, collective),scope=workspace_scope())
    graphs.materialize(compatibility, weight_pipeline=weights)
    if config.uses_init_plan:
        stages['weight_data_ready'] = time.perf_counter() - started
    from .execution_plan import PrefillExecutionPlan
    prefill_workspace = (execution.workspace('prefill.float')
                         if config.prefill_chunk_size and config.attention == 'flashinfer' else None)
    prefill = PrefillExecutionPlan(model, cache, collective.stream, config, rank,
                                  workspace=prefill_workspace,step_resources=step_resources,
                                  collective=collective)

    chunk_calls = 0
    prefill_batches = 0
    prefill_tokens = 0
    if config.prefill_chunk_size:
        from .scheduler import ChunkPlan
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
    connection.send({"rank": rank, "state": lifecycle.state, "host_cpu":host_cpu})
    while True:
        command = connection.recv()
        if command["op"] == "close":
            torch.cuda.synchronize()
            dist.barrier(group)
            lifecycle.advance("drained")
            # Diagnostics retain a local GraphEntry reference between commands.
            # Clearing the dictionary alone would leave its graph alive while
            # collective storage is released. Drop every graph owner explicitly.
            prefill.attention = None
            prefill_workspace = None
            graphs.close()
            cache.close()
            collective.close()
            dist.destroy_process_group()
            lifecycle.advance("closed")
            connection.send({"state": lifecycle.state, "rank": rank})
            return
        if command.get('kv_residency') is not None:
            with torch.cuda.stream(collective.stream):
                cache.virtual.update(command['kv_residency'])
        if command['op'] in ('kv_residency', 'kv_trim', 'kv_memory'):
            collective.stream.synchronize()
            free, total = torch.cuda.mem_get_info()
            connection.send({'rank': rank, 'kv_residency': cache.virtual.report() if cache.virtual is not None else None,
                             'device_used': total-free, 'memory': execution.memory_report()})
            continue
        if command["op"] == "execute":
            with torch.cuda.stream(collective.stream):
                samples = graphs.execute(command["plan"], use_graph=config.mode != "eager", sample=rank == 0)
            connection.send({"samples": samples})
        elif command["op"] == "prefill":
            logits = prefill(command["chunk"], command["blocks"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    token = (logits if prefill.greedy_output else logits.argmax()).item()
                else:
                    collective.stream.synchronize()
                    token = None
            chunk_calls += 1
            connection.send({"token": token})
        elif command["op"] == "prefill_batch":
            with torch.cuda.stream(collective.stream):
                cache.copy_pages(command["copies"])
            chunks = command["chunks"]
            logits = prefill.batch(chunks, command["block_tables"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    ids = (logits if prefill.greedy_output else logits.argmax(dim=-1)).cpu().tolist()
                    samples = dict(zip((c.request_id for c in chunks if c.sample), ids))
                else:
                    collective.stream.synchronize()
                    samples = {}
            chunk_calls += len(chunks)
            prefill_batches += 1
            prefill_tokens += sum(len(c.token_ids) for c in chunks)
            connection.send({"samples": samples})
        elif command["op"] == "prefill_numerics":
            from experiments.native_tp_prefill_numerics import check
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                connection.send(check(model, cache, prefill, collective, command["tokens"],
                                      graphs, command.get("forced"), command.get("dump")))
        elif command["op"] == "diagnose_decode":
            from experiments.decode_diagnosis import worker_diagnosis
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                connection.send(worker_diagnosis(command, rank, graphs, cache, collective, prefill))
        elif command["op"] == "resource_audit":
            from experiments.native_tp_resource_check import audit_worker
            connection.send(audit_worker(graphs, prefill, poison=command.get('poison', False)))
        elif command["op"] == "stats":
            connection.send({"rank": rank, "state": lifecycle.state,
                             "capture_calls": graphs.capture_calls,
                             "cuda_capture_calls": capture_observations["calls"],
                             "graph_replay_buckets": graphs.graph_replay_buckets,
                             "eager_batch_sizes": graphs.eager_batch_sizes,
                             "chunk_prefill_calls": chunk_calls,
                             "prefill_batch_calls": prefill_batches,
                             "prefill_tokens": prefill_tokens,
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
            connection.send({"rank": rank, "graphs": checks})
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
            connection.send({"rank": rank, "logits": logits})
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
    connection = Connection(args.control_fd)
    connection.send({"rank": args.rank, "pid": os.getpid()})
    try:
        request = connection.recv()
        run(connection, args.rank, TPConfig(**request["config"]), request["identity"], request["rendezvous"])
    except BaseException:
        message = traceback.format_exc()
        try:
            connection.send({"error": message, "rank": args.rank})
        finally:
            print(message, flush=True)
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    main()
