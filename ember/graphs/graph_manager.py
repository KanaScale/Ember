"""Fixed-shape decode graphs and Foundry cross-process restore.

Model weights, KV storage and input buffers exist before capture or restore.
Requests only mutate their contents; graph nodes always see stable addresses.
"""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Literal

import torch

from ember.cache.kv_cache import PagedKVStore
from ember.scheduling.scheduler import StepPlan
from ember.execution.decode_buckets import DecodeBuckets
from ember.execution.decode import DecodeExecutionPlan, GraphEntry, pack_step_inputs
from .persistence import foundry_runtime_identity, validate_ember_archive_runtime

Mode = Literal["eager", "native", "save", "load"]


class GraphManager:
    archive_snapshot = None
    prime_eager = None
    prime_after_restore = False
    defer_weights = False
    join_prefill = None
    lora_graph = None
    adapter_entries = None
    score_buffer = None
    score_replays = 0

    def __init__(
        self, model: object, cache: PagedKVStore, *, max_batch: int,
        max_context: int, mode: Mode, archive: str | Path | None = None,
        attention_backend: str = "torch", profile: bool = False, input_staging: bool = False,
        native_decode: bool = False,
        init_plan=None, execution=None, decode_plan=None,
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
        self.input_staging = input_staging
        self.native_decode = native_decode
        self.init_plan = init_plan
        self.capture_calls = 0
        self.execution = execution or DecodeExecutionPlan(
            model, cache, max_context=max_context, attention_backend=attention_backend,
            input_staging=input_staging, native_decode=native_decode, profile=profile)
        if mode in ('save', 'load'):
            from .graph_memory import GraphMemory
            cfg = self.execution.workspace_config
            self.graph_memory = GraphMemory(mode, shared=cfg is None or cfg.memory_isolation != 'graphs')
            self.execution.resource_providers += (self.graph_memory,)
        self.materialize_seconds: dict[str, float] = {}
        self.max_context = max_context
        self.archive = Path(archive) if archive is not None else None
        self.entries: dict[int, GraphEntry] = {}
        self.prefill_graphs = None
        self.prefill_startup_warmup = None
        self.graph_replay_buckets: dict[int, int] = {}
        self.eager_batch_sizes: dict[int, int] = {}
        self.execute_records: list[dict] = []
        plan = decode_plan or DecodeBuckets.resolve(max_batch)
        self.bucket_rows = plan.lookup
        self.execution.prepare_resources(plan.sizes)
        if mode == "eager" and attention_backend == "torch":
            return
        self.capture_stream = torch.cuda.Stream()
        for batch in plan.sizes:
            self.entries[batch] = self._allocate(batch)

    @property
    def plan_calls(self):
        return self.execution.plan_calls

    @property
    def plan_seconds(self):
        return self.execution.plan_seconds

    def _allocate(self, *args, **kwargs):
        return self.execution._allocate(*args, **kwargs)

    def _forward(self, *args, **kwargs):
        if (self.lora_graph is not None and self.mode=='save' and not kwargs.get('logits_required')
                and (self.adapter_entries is None or args[0].batch in self.adapter_entries)):
            with self.lora_graph.capture(self.model):
                return self.execution._forward(*args, **kwargs)
        return self.execution._forward(*args, **kwargs)

    def _resource_pointers(self):
        return self.execution._resource_pointers()

    def _fill(self, *args, **kwargs):
        return self.execution._fill(*args, **kwargs)

    def _warmup(self, entries=None) -> None:
        # Allocate lazy cuBLAS/workspace state before capture in the same order on SAVE and LOAD.
        self.capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.capture_stream), torch.inference_mode():
            for entry in self.entries.values() if entries is None else entries:
                self._forward(entry)
        torch.cuda.synchronize()
        if entries is None and self.prefill_graphs is not None:
            self.prefill_graphs.warmup()
        if entries is None and self.prefill_startup_warmup is not None:
            self.prefill_startup_warmup()

    def materialize(self, compatibility: dict, *, weight_pipeline=None) -> None:
        bind_started = time.perf_counter()
        record = None
        saved_plan = None
        if self.mode == 'load':
            record = (self.archive_snapshot.consume(self.archive) if self.archive_snapshot is not None
                      else validate_ember_archive_runtime(self.archive))
            self.materialize_seconds['metadata_read'] = time.perf_counter() - bind_started
            if os.environ.get('EMBER_LOAD_BINDINGS', '1') == '1':
                saved_plan = record['execution_resources'].get('plan')
            bind_started = time.perf_counter()
        profile = os.environ.get('EMBER_MODEL_STAGE_PROFILE') == '1'
        if profile:
            import gc
            pauses = []
            def observe(phase, info):
                pauses.append((phase, info['generation'], time.perf_counter()))
            gc.callbacks.append(observe)
        try:
            if saved_plan is None:
                self.execution.bind_execution_resources(self.entries)
            else:
                self.execution.bind_execution_resources(self.entries, saved_plan=saved_plan)
        finally:
            if profile:
                gc.callbacks.remove(observe)
        self.materialize_seconds['execution_bind'] = time.perf_counter() - bind_started
        if profile:
            self.materialize_seconds['bind_gc_seconds'] = sum(
                b[2]-a[2] for a,b in zip(pauses, pauses[1:]) if a[0]=='start' and b[0]=='stop')
            self.materialize_seconds['bind_full_gc'] = sum(
                event == 'stop' and gen == 2 for event,gen,_ in pauses)
        if self.mode in ('save', 'load'):
            self.materialize_seconds['execution_binding_source'] = 'archive' if saved_plan is not None else 'compiled'
            compatibility = {**compatibility, 'resource_plan': self.execution.workspace_plan.digest,
                             'execution_resources': self.execution.resources.digest}
        if self.mode == "eager":
            return
        if self.lora_graph is not None and self.lora_graph.layout['version']==5:
            # One optional alternate per shape, sharing the same serial input and
            # scratch leases. Pure text never runs the full adapter bank.
            from copy import copy
            limit = self.lora_graph.layout['max_group_rows']
            self.adapter_entries = {k:copy(entry) for k,entry in self.entries.items() if k<=limit}
        self._materialize(compatibility, weight_pipeline=weight_pipeline, record=record)
        for bucket, entry in self.entries.items():
            # Restore/InitPlan may have overwritten mutable attention workspace.
            entry.attention_metadata_key = None
            if entry.graph is not None:
                self.execution.pin_graph_resources(bucket)
        if self.prefill_graphs is not None:
            self.prefill_graphs.pin(self.execution.resources)

    def _materialize(self, compatibility: dict, *, weight_pipeline=None, record=None) -> None:
        if getattr(self, 'init_plan', False):
            return self._materialize_pipeline(compatibility, weight_pipeline, record=record)
        started = time.perf_counter()
        if self.mode in ("save", "load"):
            import foundry
            foundry.graph.default_capture_stream = self.capture_stream
            stage_started = time.perf_counter()
            with torch.cuda.stream(self.capture_stream):
                foundry.preallocate_cublas_workspaces()
            self.materialize_seconds["cublas_workspace"] = time.perf_counter() - stage_started
        if self.mode == "load":
            pending = self._start_restore_foundry(compatibility, record=record)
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
            self._finish_restore_foundry(pending)
        self.materialize_seconds["total_graph_materialize"] = time.perf_counter() - started

    def close(self):
        """Caller drains GPU/peer work first; destroy graphs before leases."""
        self.close_prefill()
        if self.adapter_entries:
            for entry in self.adapter_entries.values():
                if entry.graph is not None:
                    entry.graph.reset()
            self.adapter_entries = None
        for bucket, entry in self.entries.items():
            if entry.graph is not None:
                entry.graph.reset()
                entry.graph = None
                self.execution.unpin_graph_resources(bucket)
        self.entries.clear()
        self.execution.close_resources()

    def close_prefill(self):
        if self.prefill_graphs is not None:
            self.prefill_graphs.close(self.execution.resources)

    def _prime_eager(self):
        begin = time.perf_counter()
        self.prime_eager()
        end = time.perf_counter()
        self.materialize_seconds['prime_eager'] = end - begin
        self.materialize_seconds['prime_done_monotonic'] = end

    def _materialize_pipeline(self, compatibility, weights, *, record=None):
        import foundry
        from .restore_init import record_initialization, restore_initialization

        started = time.perf_counter()
        foundry.graph.default_capture_stream = self.capture_stream
        self.init_plan.prepare()
        bound = weights is None and getattr(self.execution, 'weights_bound', False)
        self.materialize_seconds['cublas_workspace'] = time.perf_counter() - started
        if self.defer_weights and (self.mode != 'load' or weights is not None):
            raise ValueError('deferred image restoration must not have a weight pipeline')
        # Allocate pinned slots before this call; producer never submits CUDA work.
        try:
            if self.mode == 'save':
                if not bound:
                    if not getattr(weights, 'started', False):
                        weights.start()
                    weights.consume()
                stage = time.perf_counter()
                self.restore_init_plan = record_initialization(self._warmup, self.init_plan.contract)
                self.materialize_seconds['warmup'] = time.perf_counter() - stage
                self.materialize_seconds['warmup_forward_calls'] = len(self.entries)
            else:
                stage = time.perf_counter()
                if record is None:
                    record = validate_ember_archive_runtime(self.archive)
                if record['compatibility'] != compatibility:
                    raise ValueError('archive and current Ember configuration differ')
                self.restore_init_plan = record['restore_init_plan']
                restore_initialization(self.restore_init_plan, self.init_plan.contract)
                self.materialize_seconds['init_plan_restore'] = time.perf_counter() - stage
                self.materialize_seconds['warmup_forward_calls'] = 0
            stage = time.perf_counter()
            self.init_plan.reset()
            self.materialize_seconds['runtime_state_reset'] = time.perf_counter() - stage
            if self.mode == 'save':
                self._capture_foundry(compatibility)
            else:
                # Final execs, not disposable prewarm graphs. Finish each graph
                # as its own future becomes ready, in SAVE allocator order.
                # CPU production may already be running from worker setup.
                if not bound and not self.defer_weights and not getattr(weights, 'started', False):
                    weights.start()
                pending = self._start_restore_foundry(compatibility, record=record)
                self.materialize_seconds['restore_submit_monotonic'] = self._restore_started
                if self.prime_eager is not None and not self.prime_after_restore:
                    self._prime_eager()
                self._finish_restore_foundry(pending)
                self.materialize_seconds['restore_handover_monotonic'] = time.perf_counter()
                if self.join_prefill is not None:
                    self.join_prefill()
                    self.join_prefill = None
                if self.prime_eager is not None and self.prime_after_restore:
                    self._prime_eager()
                # All execs can be materialized without reading any weight value.
                if bound or self.defer_weights:
                    self.materialize_seconds['weights_deferred'] = self.defer_weights
                elif getattr(weights, 'transfer_thread', None) is None:
                    weights.consume()
                else:
                    weights.finish_transfer()
                    self.materialize_seconds['transfer_join_monotonic'] = time.perf_counter()
        finally:
            if weights is not None:
                weights.close()
        if weights is not None:
            self.materialize_seconds['weight_pipeline'] = dict(weights.metrics)
        self.materialize_seconds['total_graph_materialize'] = time.perf_counter() - started

    def _capture_native(self) -> None:
        self.capture_calls += len(self.entries)
        with torch.inference_mode():
            for entry in self.entries.values():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.capture_stream):
                    entry.output = self._forward(entry)
                entry.graph = graph

    def _decode_paths(self):
        for tag,entries in ((getattr(self.execution, 'graph_kind', 'decode'),self.entries),('adapter',self.adapter_entries or {})):
            for i,entry in enumerate(entries.values()):
                yield self.archive / f'graph_{i}_{tag}_{entry.batch}.json',entry

    def _capture_foundry(self, compatibility: dict) -> None:
        self.capture_calls += len(self.entries)+len(self.adapter_entries or ())
        import foundry

        assert self.archive is not None
        self.archive.mkdir(parents=True, exist_ok=False)
        capture_seconds = 0.0
        graph_write_seconds = 0.0
        from contextlib import nullcontext
        binding = self.score_buffer.capture(self.model.lm_head) if self.score_buffer is not None else nullcontext()
        with torch.inference_mode(), binding:
            for path, entry in self._decode_paths():
                stage_started = time.perf_counter()
                graph = foundry.CUDAGraph()
                with foundry.graph(graph, pool=self.graph_memory.pool):
                    plain = self.adapter_entries and entry is self.entries[entry.batch]
                    output = self.execution._forward(entry) if plain else self._forward(entry)
                capture_seconds += time.perf_counter() - stage_started
                stage_started = time.perf_counter()
                graph.save(str(path), output)
                graph_write_seconds += time.perf_counter() - stage_started
                entry.graph = graph
                entry.output = self.graph_memory.borrow_output(output, graph)
                del output
        if self.prefill_graphs is not None:
            extra=self.prefill_graphs
            p=extra.prefill
            self.capture_calls+=len(extra.entries)
            try:
                foundry.graph.default_capture_stream=p.stream
                with torch.cuda.stream(p.stream),torch.inference_mode(),p.output_scope():
                    with p.cache.diagnostic_blocks(range(extra.capture_blocks)):
                        for entry in extra.entries:
                            extra.plan(entry,entry.chunks,entry.tables)
                            inputs=extra.forward(entry)
                            stage_started=time.perf_counter()
                            graph=foundry.CUDAGraph()
                            with foundry.graph(graph,pool=extra.pool):
                                output=extra.model_forward(entry,inputs)
                            capture_seconds+=time.perf_counter()-stage_started
                            stage_started=time.perf_counter()
                            graph.save(str(self.archive/(entry.name+'.json')),output)
                            graph_write_seconds+=time.perf_counter()-stage_started
                            entry.graph=graph
                            if entry.mixed:
                                entry.output=self.graph_memory.borrow_output(output,graph)
                                del output
            finally:
                foundry.graph.default_capture_stream=self.capture_stream
            torch.cuda.synchronize()
        self.materialize_seconds["foundry_capture"] = capture_seconds
        self.materialize_seconds["graph_archive_write"] = graph_write_seconds
        manifest_args = {}
        if "enable_templates" in inspect.signature(foundry.save_graph_manifest).parameters:
            manifest_args["enable_templates"] = True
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
            "resource_plan": self.execution.workspace_plan.description(),
            "execution_resources": self.execution.resources.description(),
        }
        if getattr(self, 'init_plan', False):
            record['restore_init_plan'] = self.restore_init_plan
        stage_started = time.perf_counter()
        (self.archive / "ember.json").write_text(json.dumps(record, indent=2))
        self.materialize_seconds["metadata_write"] = time.perf_counter() - stage_started
        foundry.stop_allocation_region()

    def _start_restore_foundry(self, compatibility: dict, *, record):
        import foundry

        assert self.archive is not None
        if record["compatibility"] != compatibility:
            raise ValueError("archive and current Ember configuration differ")
        if record.get('resource_plan') != self.execution.workspace_plan.description():
            raise ValueError('archive resource plan differs; create a new SAVE')
        if record.get('execution_resources') != self.execution.resources.description():
            raise ValueError('archive execution resource contract differs; create a new SAVE')
        pointers = {str(size): entry.pointers() for size, entry in self.entries.items()}
        if pointers != record["buffers"]:
            raise RuntimeError("static input addresses differ from SAVE")
        if self._resource_pointers() != record["resources"]:
            raise RuntimeError("model or KV cache addresses differ from SAVE")
        final = int(record["final_alloc_offset"])
        stage_started = time.perf_counter()
        current = foundry.get_current_alloc_offset()
        if final > current:
            # Mapping does not advance the allocation cursor. Warmup consumes
            # this span in its original order before finish replays SAVE events.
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
        paths = [str(path) for path,_ in self._decode_paths()]
        if self.prefill_graphs is not None:
            paths += [str(self.archive/(e.name+'.json')) for e in self.prefill_graphs.entries]
        self._restore_started = time.perf_counter()
        pending = foundry.CUDAGraph.start_graph_builds(paths)
        self.materialize_seconds["graph_build_submit"] = time.perf_counter() - self._restore_started
        return pending

    def _finish_restore_foundry(self, pending) -> None:
        import foundry

        stage_started = time.perf_counter()
        from itertools import chain
        extra = self.adapter_entries or {}
        for index, entry in enumerate(chain(self.entries.values(),extra.values())):
            graph, output = foundry.CUDAGraph.finish_one_graph_load(pending, index)
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("restored graph has no logits output")
            entry.graph, entry.output = graph, output
            if getattr(self, 'init_plan', False):
                self.materialize_seconds.setdefault('bucket_restored_seconds', {})[str(entry.batch)] = (
                    time.perf_counter() - self._restore_started)
        if self.prefill_graphs is not None:
            for index,entry in enumerate(self.prefill_graphs.entries,len(self.entries)+len(self.adapter_entries or ())):
                entry.graph,output=foundry.CUDAGraph.finish_one_graph_load(pending,index)
                if getattr(entry,'mixed',False):
                    p=self.prefill_graphs.prefill
                    if (not isinstance(output,torch.Tensor) or output.shape!=(entry.shape[0],p.model.config.hidden_size)
                            or output.dtype!=p.cache.compute_dtype or output.device!=p.cache.key.device):
                        raise RuntimeError('invalid restored mixed backbone hidden states')
                    entry.output=output
        self.materialize_seconds["graph_finish_wait_and_handover"] = time.perf_counter() - stage_started
        # Runtime build duration includes its synchronous parse and background
        # work, but excludes the overlapping framework warmup. Do not sum these.
        self.materialize_seconds["graph_build"] = pending.build_seconds
        self.materialize_seconds["graph_restore_window"] = time.perf_counter() - self._restore_started
        foundry.stop_allocation_region()

    def replay(self, entry, plan):
        if self.adapter_entries and getattr(plan,'adapter_slots',()):
            entry = self.adapter_entries[entry.batch]
        entry.graph.replay()
        self.graph_replay_buckets[entry.batch] = self.graph_replay_buckets.get(entry.batch,0)+1
        return entry.output

    def prepare(self, plan):
        entry = self.entries[self.bucket_rows[len(plan.tasks)]]
        return self.execution.prepare(entry,plan)

    def execute(self, plan: StepPlan, *, use_graph: bool, sample: bool = True,
                token_relay=None, ticket=None, prepared=None) -> dict[str, int]:
        if not plan.tasks:
            return {}
        if plan.copies:
            self.cache.copy_pages(plan.copies)
        started = time.perf_counter() if self.profile else 0.0
        plan_before = self.plan_seconds
        if use_graph and (self.mode != "eager" or self.attention_backend == "flashinfer"):
            entry = self.entries[self.bucket_rows[len(plan.tasks)]]
        else:
            entry = self._allocate(len(plan.tasks), decode_bucket=False)
        # The worker drains before input reuse. A relay leaves completion to
        # that boundary; synchronous callers retain their existing semantics.
        self._fill(entry, plan, track_copy=False, prepared=prepared)
        if token_relay is not None:
            token_relay.resolve_inputs(entry, plan)
        filled = time.perf_counter() if self.profile else 0.0
        with torch.inference_mode():
            if use_graph and entry.graph is not None:
                output = self.replay(entry,plan)
            else:
                output = self._forward(entry, use_flashinfer=use_graph)
                batch_size = len(plan.tasks)
                self.eager_batch_sizes[batch_size] = self.eager_batch_sizes.get(batch_size, 0) + 1
            launched = time.perf_counter() if self.profile else 0.0
            if token_relay is not None:
                token_relay.capture(output, plan, ticket)
                ids = None
            elif sample and any(task.sample for task in plan.tasks):
                selected = output[:len(plan.tasks)]
                ids = (selected if self.execution.greedy_output else selected.argmax(dim=-1)).cpu().tolist()
            else:
                # Keep step completion before the next host attention plan,
                # without redundant argmax/D2H on prefill or non-sampling ranks.
                torch.cuda.current_stream().synchronize()
                ids = None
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
        return {task.request_id: ids[row] for row, task in enumerate(plan.tasks) if task.sample} if ids is not None else {}
