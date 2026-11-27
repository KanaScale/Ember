"""Fixed-shape decode graphs and Foundry cross-process restore.

Model weights, KV storage and input buffers exist before capture or restore.
Requests only mutate their contents; graph nodes always see stable addresses.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from .kv_cache import PagedKVStore
from .scheduler import StepPlan

Mode = Literal["eager", "native", "save", "load"]


@dataclass
class GraphEntry:
    batch: int
    token_ids: torch.Tensor
    positions: torch.Tensor
    write_slots: torch.Tensor
    context_slots: torch.Tensor
    context_lengths: torch.Tensor
    graph: object | None = None
    output: torch.Tensor | None = None

    def pointers(self) -> dict[str, int]:
        return {
            name: getattr(self, name).data_ptr()
            for name in ("token_ids", "positions", "write_slots", "context_slots", "context_lengths")
        }


class GraphManager:
    def __init__(
        self, model: object, cache: PagedKVStore, *, max_batch: int,
        max_context: int, mode: Mode, archive: str | Path | None = None,
    ):
        if mode not in ("eager", "native", "save", "load"):
            raise ValueError(f"unknown graph mode: {mode}")
        if mode in ("save", "load") and archive is None:
            raise ValueError("Foundry SAVE/LOAD requires an archive directory")
        self.model, self.cache, self.mode = model, cache, mode
        self.max_context = max_context
        self.archive = Path(archive) if archive is not None else None
        self.entries: dict[int, GraphEntry] = {}
        self.graph_replay_buckets: dict[int, int] = {}
        self.eager_batch_sizes: dict[int, int] = {}
        if mode == "eager":
            return
        self.capture_stream = torch.cuda.Stream()
        batch = 1
        while batch < max_batch:
            self.entries[batch] = self._allocate(batch)
            batch *= 2
        self.entries[batch] = self._allocate(batch)

    def _allocate(self, batch: int) -> GraphEntry:
        return GraphEntry(
            batch=batch,
            token_ids=torch.zeros(batch, device="cuda", dtype=torch.long),
            positions=torch.zeros(batch, device="cuda", dtype=torch.long),
            write_slots=torch.zeros(batch, device="cuda", dtype=torch.long),
            context_slots=torch.zeros((batch, self.max_context), device="cuda", dtype=torch.long),
            context_lengths=torch.ones(batch, device="cuda", dtype=torch.long),
        )

    def _forward(self, entry: GraphEntry) -> torch.Tensor:
        return self.model(
            entry.token_ids, entry.positions, entry.write_slots,
            entry.context_slots, entry.context_lengths, self.cache,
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
        if self.mode in ("save", "load"):
            import foundry
            foundry.graph.default_capture_stream = self.capture_stream
            with torch.cuda.stream(self.capture_stream):
                foundry.preallocate_cublas_workspaces()
        self._warmup()
        if self.mode == "native":
            self._capture_native()
        elif self.mode == "save":
            self._capture_foundry(compatibility)
        else:
            self._restore_foundry(compatibility)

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
        with torch.inference_mode():
            for index, entry in enumerate(self.entries.values()):
                graph = foundry.CUDAGraph()
                with foundry.graph(graph):
                    output = self._forward(entry)
                graph.save(str(self.archive / f"graph_{index}_decode_{entry.batch}.json"), output)
                entry.graph, entry.output = graph, output
        manifest_args = {}
        if "enable_templates" in inspect.signature(foundry.save_graph_manifest).parameters:
            manifest_args["enable_templates"] = False
        foundry.save_graph_manifest(str(self.archive), **manifest_args)
        foundry.ops.pack_fatbins_to_folder(str(self.archive))
        foundry.ops.set_pack_fatbins_on_exit(False)
        record = {
            "format_version": 1,
            "compatibility": compatibility,
            "final_alloc_offset": foundry.get_current_alloc_offset(),
            "buffers": {str(size): entry.pointers() for size, entry in self.entries.items()},
            "resources": self._resource_pointers(),
        }
        (self.archive / "ember.json").write_text(json.dumps(record, indent=2))
        foundry.stop_allocation_region()

    def _restore_foundry(self, compatibility: dict) -> None:
        import foundry

        assert self.archive is not None
        record = json.loads((self.archive / "ember.json").read_text())
        if record["format_version"] != 1 or record["compatibility"] != compatibility:
            raise ValueError("archive and current Ember configuration differ")
        pointers = {str(size): entry.pointers() for size, entry in self.entries.items()}
        if pointers != record["buffers"]:
            raise RuntimeError("static input addresses differ from SAVE")
        if self._resource_pointers() != record["resources"]:
            raise RuntimeError("model or KV cache addresses differ from SAVE")
        final = int(record["final_alloc_offset"])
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
        paths = [
            str(self.archive / f"graph_{index}_decode_{entry.batch}.json")
            for index, entry in enumerate(self.entries.values())
        ]
        pending = foundry.CUDAGraph.start_graph_builds(paths)
        for index, entry in enumerate(self.entries.values()):
            graph, output = foundry.CUDAGraph.finish_one_graph_load(pending, index)
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("restored graph has no logits output")
            entry.graph, entry.output = graph, output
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

    def execute(self, plan: StepPlan, *, use_graph: bool) -> dict[str, int]:
        if not plan.tasks:
            return {}
        if use_graph and self.mode != "eager":
            size = min(size for size in self.entries if size >= len(plan.tasks))
            entry = self.entries[size]
        else:
            entry = self._allocate(len(plan.tasks))
        self._fill(entry, plan)
        with torch.inference_mode():
            if use_graph and entry.graph is not None:
                entry.graph.replay()
                self.graph_replay_buckets[entry.batch] = self.graph_replay_buckets.get(entry.batch, 0) + 1
                output = entry.output
            else:
                output = self._forward(entry)
                batch_size = len(plan.tasks)
                self.eager_batch_sizes[batch_size] = self.eager_batch_sizes.get(batch_size, 0) + 1
            assert output is not None
            ids = output[:len(plan.tasks)].argmax(dim=-1).cpu().tolist()
        return {task.request_id: ids[row] for row, task in enumerate(plan.tasks) if task.sample}
