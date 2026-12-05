"""One GPU worker. Capture and restore are peers in the startup lifecycle."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
    from .models.tp_fastpath import vocab_partition_width
    vocab_width = vocab_partition_width(global_config.vocab_size, config.world_size)
    collective = TPCollective(group, capacity * global_config.hidden_size, dtype,
        fastpath=config.decode_fastpath,
        push_reduce=config.decode_fusion,
        borrow_reduce_output=config.borrow_reduce_output,
        gather_capacity=bucket * config.world_size * vocab_width if config.decode_fastpath else 0)
    delayed_weights = config.uses_init_plan
    model = adapter.create_model(collective, dtype, deferred=delayed_weights)
    geometry = CacheGeometry(global_config.num_hidden_layers, config.num_blocks, config.block_size,
                             model.config.num_key_value_heads, global_config.head_dim)
    cache = PagedKVStore(geometry, device="cuda", dtype=dtype)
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
    }
    if config.attention == "flashinfer":
        import importlib.metadata
        compatibility["flashinfer"] = importlib.metadata.version("flashinfer-python")
    from .execution_plan import DecodeExecutionPlan
    from .execution_backend import bind_initialization
    execution = DecodeExecutionPlan(model, cache, max_context=config.max_context,
        attention_backend=config.attention, input_staging=config.decode_fastpath,
        native_decode=config.decode_fusion, resource_providers=(collective.pointers,))
    graphs = GraphManager(model, cache, max_batch=config.max_batch, max_context=config.max_context,
                            mode=config.mode, archive=rank_archive, attention_backend=config.attention,
                            profile=False, input_staging=config.decode_fastpath,
                            native_decode=config.decode_fusion, execution=execution,
                            init_plan=bind_initialization(config, cache, collective))
    graphs.capture_stream = collective.stream
    dist.barrier(group)
    weights = None
    if config.uses_init_plan:
        from .weight_pipeline import WeightPipeline
        weights = WeightPipeline(model, adapter.weight_shards(model, collective))
    graphs.materialize(compatibility, weight_pipeline=weights)
    if config.uses_init_plan:
        stages['weight_data_ready'] = time.perf_counter() - started
    from .execution_plan import PrefillExecutionPlan
    prefill = PrefillExecutionPlan(model, cache, collective.stream, config, rank)

    chunk_calls = 0
    prefill_batches = 0
    prefill_tokens = 0
    if config.prefill_chunk_size:
        from .scheduler import ChunkPlan
        count = min(2, config.block_size, config.prefill_chunk_size)
        prefill(ChunkPlan("warmup", 0, (1,) * count, tuple(range(count)), (), True), (0,))
        collective.stream.synchronize()
    stages["prefill_ready"] = time.perf_counter() - started
    torch.cuda.synchronize()
    dist.barrier(group)
    lifecycle.advance("graphs_ready")
    if config.mode == "load" and graphs.capture_calls:
        raise RuntimeError("LOAD must never capture or fall back")
    stages["graphs_ready"] = time.perf_counter() - started
    connection.send({"rank": rank, "state": lifecycle.state, "capture_calls": graphs.capture_calls,
                     "cuda_capture_calls": capture_observations["calls"],
                     "stages": stages, "graph_materialize": graphs.materialize_seconds,
                     "collective": collective.algorithm, "compatibility": compatibility,
                     "pointers": collective.pointers()})
    command = connection.recv()
    if command != {"op": "commit_ready"}:
        raise RuntimeError("expected full-group readiness commit")
    dist.barrier(group)
    lifecycle.advance("ready")
    connection.send({"rank": rank, "state": lifecycle.state})
    while True:
        command = connection.recv()
        if command["op"] == "close":
            torch.cuda.synchronize()
            dist.barrier(group)
            lifecycle.advance("drained")
            # Diagnostics retain a local GraphEntry reference between commands.
            # Clearing the dictionary alone would leave its graph alive while
            # collective storage is released. Drop every graph owner explicitly.
            for entry in graphs.entries.values():
                if entry.graph is not None:
                    entry.graph.reset()
                entry.graph = None
            graphs.entries.clear()
            collective.close()
            dist.destroy_process_group()
            lifecycle.advance("closed")
            connection.send({"state": lifecycle.state, "rank": rank})
            return
        if command["op"] == "execute":
            with torch.cuda.stream(collective.stream):
                samples = graphs.execute(command["plan"], use_graph=config.mode != "eager", sample=rank == 0)
            connection.send({"samples": samples})
        elif command["op"] == "prefill":
            logits = prefill(command["chunk"], command["blocks"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    token = logits.argmax().item()  # D2H completes this stream's work.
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
                    ids = logits.argmax(dim=-1).cpu().tolist()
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
            connection.send(check(model, cache, prefill, collective, command["tokens"],
                                  graphs, command.get("forced"), command.get("dump")))
        elif command["op"] == "diagnose_decode":
            from experiments.decode_diagnosis import worker_diagnosis
            connection.send(worker_diagnosis(command, rank, graphs, cache, collective, prefill))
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
                             "lifecycle": lifecycle.history})
        elif command["op"] == "validate":
            import hashlib
            from .scheduler import StepPlan, TokenTask
            checks = []
            with torch.cuda.stream(collective.stream), torch.inference_mode():
                for size, entry in graphs.entries.items():
                    # Idle-only validation owns and clears the entire KV store.
                    if size > geometry.total_slots:
                        raise ValueError("diagnostic bucket exceeds KV capacity")
                    plan = StepPlan(tuple(TokenTask(str(row), row + 1, 0, row,
                                                   (row,), 1, True) for row in range(size)))
                    graphs._fill(entry, plan)
                    entry.output.fill_(float("nan"))
                    entry.graph.replay()
                    actual = entry.output.clone()
                    expected = graphs._forward(entry)
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(actual).all()):
                        raise AssertionError("graph did not overwrite finite logits")
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    checks.append({"batch": size, "max_absolute_error": (actual-expected).abs().max().item(),
                                   "logits_sha256": hashlib.sha256(
                                       actual.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()})
                cache.key.zero_()
                cache.value.zero_()
                torch.cuda.synchronize()
            connection.send({"rank": rank, "graphs": checks})
        elif command["op"] == "teacher":
            from .scheduler import StepPlan, TokenTask
            if len(command["tokens"]) + config.block_size > geometry.total_slots:
                raise ValueError("diagnostic context exceeds KV storage")
            entry = graphs.entries[1]
            with torch.cuda.stream(collective.stream), torch.inference_mode():
                cache.key.zero_()
                cache.value.zero_()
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
                        if config.mode == "eager":
                            output = graphs._forward(entry)
                        else:
                            entry.graph.replay()
                            output = entry.output
                logits = output[0].float().cpu().tolist()
                cache.key.zero_()
                cache.value.zero_()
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
