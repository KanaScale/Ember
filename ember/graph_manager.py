"""Fixed-shape decode graphs and Foundry cross-process restore.

Model weights, KV storage and input buffers exist before capture or restore.
Requests only mutate their contents; graph nodes always see stable addresses.
"""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from .kv_cache import PagedKVStore
from .scheduler import StepPlan
from .persistence import foundry_runtime_identity, validate_ember_archive_runtime

Mode = Literal["eager", "native", "save", "load"]


@dataclass
class GraphEntry:
    batch: int
    token_ids: torch.Tensor
    positions: torch.Tensor
    write_slots: torch.Tensor
    context_slots: torch.Tensor
    context_lengths: torch.Tensor
    page_indptr: torch.Tensor | None = None
    page_indices: torch.Tensor | None = None
    last_page_len: torch.Tensor | None = None
    float_workspace: torch.Tensor | None = None
    decode_attention: object | None = None
    graph: object | None = None
    output: torch.Tensor | None = None

    def pointers(self) -> dict[str, int]:
        pointers = {
            name: getattr(self, name).data_ptr()
            for name in ("token_ids", "positions", "write_slots", "context_slots", "context_lengths")
        }
        for name in ("page_indptr", "page_indices", "last_page_len", "float_workspace"):
            tensor = getattr(self, name)
            if tensor is not None:
                pointers[name] = tensor.data_ptr()
        if self.decode_attention is not None:
            pointers["int_workspace"] = self.decode_attention._int_workspace_buffer.data_ptr()
        return pointers


class GraphManager:
    def __init__(
        self, model: object, cache: PagedKVStore, *, max_batch: int,
        max_context: int, mode: Mode, archive: str | Path | None = None,
        attention_backend: str = "torch", profile: bool = False,
    ):
        if mode not in ("eager", "native", "save", "load"):
            raise ValueError(f"unknown graph mode: {mode}")
        if mode in ("save", "load") and archive is None:
            raise ValueError("Foundry SAVE/LOAD requires an archive directory")
        if attention_backend not in ("torch", "flashinfer"):
            raise ValueError(f"unknown attention backend: {attention_backend}")
        self.model, self.cache, self.mode = model, cache, mode
        self.attention_backend = attention_backend
        self.profile = profile
        self.plan_calls = 0
        self.plan_seconds = 0.0
        self.materialize_seconds: dict[str, float] = {}
        self.max_context = max_context
        self.archive = Path(archive) if archive is not None else None
        self.entries: dict[int, GraphEntry] = {}
        self.graph_replay_buckets: dict[int, int] = {}
        self.eager_batch_sizes: dict[int, int] = {}
        self.execute_records: list[dict] = []
        if mode == "eager" and attention_backend == "torch":
            return
        self.capture_stream = torch.cuda.Stream()
        batch = 1
        while batch < max_batch:
            self.entries[batch] = self._allocate(batch)
            batch *= 2
        self.entries[batch] = self._allocate(batch)

    def _allocate(self, batch: int, *, decode_bucket: bool = True) -> GraphEntry:
        entry = GraphEntry(
            batch=batch,
            token_ids=torch.zeros(batch, device="cuda", dtype=torch.long),
            positions=torch.zeros(batch, device="cuda", dtype=torch.long),
            write_slots=torch.zeros(batch, device="cuda", dtype=torch.long),
            context_slots=torch.zeros((batch, self.max_context), device="cuda", dtype=torch.long),
            context_lengths=torch.ones(batch, device="cuda", dtype=torch.long),
        )
        if self.attention_backend == "flashinfer" and decode_bucket:
            from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

            max_pages = batch * ((self.max_context + self.cache.geometry.block_size - 1)
                                 // self.cache.geometry.block_size)
            entry.page_indptr = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
            entry.page_indices = torch.zeros(max_pages, device="cuda", dtype=torch.int32)
            entry.last_page_len = torch.ones(batch, device="cuda", dtype=torch.int32)
            entry.float_workspace = torch.zeros(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)
            entry.decode_attention = BatchDecodeWithPagedKVCacheWrapper(
                entry.float_workspace, kv_layout="NHD", use_cuda_graph=True,
                paged_kv_indptr_buffer=entry.page_indptr,
                paged_kv_indices_buffer=entry.page_indices,
                paged_kv_last_page_len_buffer=entry.last_page_len,
            )
            self._plan_attention(entry, [0] + list(range(1, batch + 1)), [0] * batch, [1] * batch)
        return entry

    def _plan_attention(self, entry: GraphEntry, indptr: list[int], indices: list[int], lengths: list[int]) -> None:
        assert entry.decode_attention is not None
        geometry = self.cache.geometry
        config = self.model.config
        started = time.perf_counter() if self.profile else 0.0
        entry.decode_attention.plan(
            torch.tensor(indptr, dtype=torch.int32),
            torch.tensor(indices, dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.int32),
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=geometry.kv_heads,
            head_dim=geometry.head_dim,
            page_size=geometry.block_size,
            q_data_type=self.cache.key.dtype,
            kv_data_type=self.cache.key.dtype,
            disable_split_kv=True,
            non_blocking=False,
        )
        if self.profile:
            self.plan_calls += 1
            self.plan_seconds += time.perf_counter() - started

    def _forward(self, entry: GraphEntry, *, use_flashinfer: bool = True) -> torch.Tensor:
        return self.model(
            entry.token_ids, entry.positions, entry.write_slots,
            entry.context_slots, entry.context_lengths, self.cache,
            entry.decode_attention if use_flashinfer else None,
        )

    def _resource_pointers(self) -> dict[str, int]:
        pointers = {f"weight:{name}": tensor.data_ptr() for name, tensor in self.model.named_parameters()}
        pointers.update({f"buffer:{name}": tensor.data_ptr() for name, tensor in self.model.named_buffers()})
        pointers["kv:key"] = self.cache.key.data_ptr()
        pointers["kv:value"] = self.cache.value.data_ptr()
        return pointers

    def _warmup(self) -> None:
        # Allocate lazy cuBLAS/workspace state before capture in the same order on SAVE and LOAD.
        self.capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.capture_stream), torch.inference_mode():
            for entry in self.entries.values():
                self._forward(entry)
        torch.cuda.synchronize()

    def materialize(self, compatibility: dict) -> None:
        if self.mode == "eager":
            return
        started = time.perf_counter()
        if self.mode in ("save", "load"):
            import foundry
            foundry.graph.default_capture_stream = self.capture_stream
            stage_started = time.perf_counter()
            with torch.cuda.stream(self.capture_stream):
                foundry.preallocate_cublas_workspaces()
            self.materialize_seconds["cublas_workspace"] = time.perf_counter() - stage_started
        stage_started = time.perf_counter()
        self._warmup()
        self.materialize_seconds["warmup"] = time.perf_counter() - stage_started
        if self.mode == "native":
            stage_started = time.perf_counter()
            self._capture_native()
            self.materialize_seconds["native_capture"] = time.perf_counter() - stage_started
        elif self.mode == "save":
            self._capture_foundry(compatibility)
        else:
            self._restore_foundry(compatibility)
        self.materialize_seconds["total_graph_materialize"] = time.perf_counter() - started

    def _capture_native(self) -> None:
        with torch.inference_mode():
            for entry in self.entries.values():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.capture_stream):
                    entry.output = self._forward(entry)
                entry.graph = graph

    def _capture_foundry(self, compatibility: dict) -> None:
        import foundry

        assert self.archive is not None
        self.archive.mkdir(parents=True, exist_ok=False)
        capture_seconds = 0.0
        graph_write_seconds = 0.0
        with torch.inference_mode():
            for index, entry in enumerate(self.entries.values()):
                stage_started = time.perf_counter()
                graph = foundry.CUDAGraph()
                with foundry.graph(graph):
                    output = self._forward(entry)
                capture_seconds += time.perf_counter() - stage_started
                stage_started = time.perf_counter()
                graph.save(str(self.archive / f"graph_{index}_decode_{entry.batch}.json"), output)
                graph_write_seconds += time.perf_counter() - stage_started
                entry.graph, entry.output = graph, output
        self.materialize_seconds["foundry_capture"] = capture_seconds
        self.materialize_seconds["graph_archive_write"] = graph_write_seconds
        manifest_args = {}
        if "enable_templates" in inspect.signature(foundry.save_graph_manifest).parameters:
            manifest_args["enable_templates"] = False
        stage_started = time.perf_counter()
        foundry.save_graph_manifest(str(self.archive), **manifest_args)
        self.materialize_seconds["manifest_write"] = time.perf_counter() - stage_started
        stage_started = time.perf_counter()
        foundry.ops.pack_fatbins_to_folder(str(self.archive))
        self.materialize_seconds["fatbin_pack"] = time.perf_counter() - stage_started
        foundry.ops.set_pack_fatbins_on_exit(False)
        record = {
            "format_version": 2,
            "runtime_identity": foundry_runtime_identity(),
            "compatibility": compatibility,
            "final_alloc_offset": foundry.get_current_alloc_offset(),
            "buffers": {str(size): entry.pointers() for size, entry in self.entries.items()},
            "resources": self._resource_pointers(),
        }
        stage_started = time.perf_counter()
        (self.archive / "ember.json").write_text(json.dumps(record, indent=2))
        self.materialize_seconds["metadata_write"] = time.perf_counter() - stage_started
        foundry.stop_allocation_region()

    def _restore_foundry(self, compatibility: dict) -> None:
        import foundry

        assert self.archive is not None
        stage_started = time.perf_counter()
        record = validate_ember_archive_runtime(self.archive)
        self.materialize_seconds["metadata_read"] = time.perf_counter() - stage_started
        if record["compatibility"] != compatibility:
            raise ValueError("archive and current Ember configuration differ")
        pointers = {str(size): entry.pointers() for size, entry in self.entries.items()}
        if pointers != record["buffers"]:
            raise RuntimeError("static input addresses differ from SAVE")
        if self._resource_pointers() != record["resources"]:
            raise RuntimeError("model or KV cache addresses differ from SAVE")
        final = int(record["final_alloc_offset"])
        stage_started = time.perf_counter()
        current = foundry.get_current_alloc_offset()
        if final > current:
            # Foundry rc5 exposes preallocate_ranges; older integrations expose
            # preallocate_region for the contiguous remainder instead.
            preallocate_ranges = getattr(foundry.ops, "preallocate_ranges", None)
            if preallocate_ranges is not None:
                mapped = preallocate_ranges([(current, final - current)], final)
            else:
                mapped = foundry.preallocate_region(final - current)
            if not mapped:
                raise RuntimeError("could not map the saved Foundry allocation range")
        self.materialize_seconds["address_mapping"] = time.perf_counter() - stage_started
        paths = [
            str(self.archive / f"graph_{index}_decode_{entry.batch}.json")
            for index, entry in enumerate(self.entries.values())
        ]
        stage_started = time.perf_counter()
        pending = foundry.CUDAGraph.start_graph_builds(paths)
        for index, entry in enumerate(self.entries.values()):
            graph, output = foundry.CUDAGraph.finish_one_graph_load(pending, index)
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("restored graph has no logits output")
            entry.graph, entry.output = graph, output
        self.materialize_seconds["graph_build"] = time.perf_counter() - stage_started
        foundry.stop_allocation_region()

    def _fill(self, entry: GraphEntry, plan: StepPlan) -> None:
        size = entry.batch
        token_ids = [0] * size
        positions = [0] * size
        write_slots = [0] * size
        lengths = [1] * size
        contexts = [[0] * self.max_context for _ in range(size)]
        for row, task in enumerate(plan.tasks):
            token_ids[row] = task.token_id
            positions[row] = task.position
            write_slots[row] = task.write_slot
            lengths[row] = task.context_length
            contexts[row][:task.context_length] = task.context_slots
        for tensor, values in (
            (entry.token_ids, token_ids), (entry.positions, positions),
            (entry.write_slots, write_slots), (entry.context_lengths, lengths),
            (entry.context_slots, contexts),
        ):
            tensor.copy_(torch.tensor(values, device="cuda", dtype=torch.long))
        if entry.decode_attention is not None:
            indptr = [0]
            indices = []
            last_page_len = []
            block_size = self.cache.geometry.block_size
            for task in plan.tasks:
                indices.extend(slot // block_size for slot in task.context_slots[::block_size])
                indptr.append(len(indices))
                last_page_len.append((task.context_length - 1) % block_size + 1)
            for _ in range(size - len(plan.tasks)):
                indices.append(0)
                indptr.append(len(indices))
                last_page_len.append(1)
            self._plan_attention(entry, indptr, indices, last_page_len)

    def execute(self, plan: StepPlan, *, use_graph: bool) -> dict[str, int]:
        if not plan.tasks:
            return {}
        started = time.perf_counter() if self.profile else 0.0
        plan_before = self.plan_seconds
        if use_graph and (self.mode != "eager" or self.attention_backend == "flashinfer"):
            size = min(size for size in self.entries if size >= len(plan.tasks))
            entry = self.entries[size]
        else:
            entry = self._allocate(len(plan.tasks), decode_bucket=False)
        self._fill(entry, plan)
        filled = time.perf_counter() if self.profile else 0.0
        with torch.inference_mode():
            if use_graph and entry.graph is not None:
                entry.graph.replay()
                self.graph_replay_buckets[entry.batch] = self.graph_replay_buckets.get(entry.batch, 0) + 1
                output = entry.output
            else:
                output = self._forward(entry, use_flashinfer=use_graph)
                batch_size = len(plan.tasks)
                self.eager_batch_sizes[batch_size] = self.eager_batch_sizes.get(batch_size, 0) + 1
            assert output is not None
            launched = time.perf_counter() if self.profile else 0.0
            ids = output[:len(plan.tasks)].argmax(dim=-1).cpu().tolist()
        if self.profile:
            sampled = time.perf_counter()
            self.execute_records.append({
                "request_ids": [task.request_id for task in plan.tasks],
                "batch_size": len(plan.tasks),
                "bucket": entry.batch,
                "graph_replay": use_graph and entry.graph is not None,
                "fill_seconds": filled - started,
                "plan_seconds": self.plan_seconds - plan_before,
                "launch_seconds": launched - filled,
                "sample_sync_seconds": sampled - launched,
                "total_seconds": sampled - started,
            })
        return {task.request_id: ids[row] for row, task in enumerate(plan.tasks) if task.sample}
