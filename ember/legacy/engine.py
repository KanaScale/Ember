"""Single GPU worker: tokenize, schedule, execute, and complete requests."""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ember.graphs.graph_manager import GraphManager, Mode
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.qwen3 import Qwen3Config, load_qwen3
from ember.scheduling.scheduler import Request, Scheduler, StepPlan, next_chunk_request
from ember.scheduling.generation import StopTokens


class Engine:
    def __init__(
        self, model_dir: str | Path, *, mode: Mode = "eager", archive: str | Path | None = None,
        max_batch: int = 4, max_context: int = 256, block_size: int = 16,
        num_blocks: int = 128, dtype: str = "bfloat16", attention_backend: str = "torch",
        profile: bool = False, graph_prefill: bool = False, full_prefill: bool = False,
        prefill_chunk_size: int | None = None, chunk_attention_backend: str = "torch",
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("Ember requires one CUDA GPU")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("this prototype requires exactly one visible CUDA GPU")
        if dtype not in ("bfloat16", "float16"):
            raise ValueError("dtype must be bfloat16 or float16")
        if graph_prefill and attention_backend != "flashinfer":
            raise ValueError("graph_prefill requires FlashInfer attention")
        if graph_prefill and full_prefill:
            raise ValueError("choose one prefill strategy")
        if prefill_chunk_size is not None:
            if prefill_chunk_size < 1:
                raise ValueError("prefill_chunk_size must be positive")
            if graph_prefill or full_prefill:
                raise ValueError("choose one prefill strategy")
        if chunk_attention_backend not in ("torch", "flashinfer"):
            raise ValueError("unknown chunk attention backend")
        if chunk_attention_backend == "flashinfer" and prefill_chunk_size is None:
            raise ValueError("FlashInfer chunk attention requires prefill_chunk_size")
        started = time.perf_counter()
        self.profile = profile
        self.graph_prefill = graph_prefill
        self.full_prefill = full_prefill
        self.prefill_chunk_size = prefill_chunk_size
        self.chunk_attention_backend = chunk_attention_backend
        self.model_dir = Path(model_dir).resolve()
        config = Qwen3Config.from_directory(self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), trust_remote_code=False, use_fast=True,
        )
        tokenizer_ready = time.perf_counter()
        self.stop_tokens = StopTokens(self.model_dir, self.tokenizer.eos_token_id)
        model_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = load_qwen3(self.model_dir, dtype=model_dtype)
        model_ready = time.perf_counter()
        geometry = CacheGeometry(
            config.num_hidden_layers, num_blocks, block_size,
            config.num_key_value_heads, config.head_dim,
        )
        self.cache = PagedKVStore(geometry, device="cuda", dtype=model_dtype)
        cache_ready = time.perf_counter()
        self.scheduler = Scheduler(
            max_batch=max_batch, max_context=max_context,
            block_size=block_size, num_blocks=num_blocks,
        )
        self.graphs = GraphManager(
            self.model, self.cache, max_batch=max_batch, max_context=max_context,
            mode=mode, archive=archive, attention_backend=attention_backend, profile=profile,
        )
        graph_buffers_ready = time.perf_counter()
        compatibility = {
            "model_dir": str(self.model_dir),
            "config_sha256": hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest(),
            "checkpoint_files": [(p.name, p.stat().st_size) for p in sorted(self.model_dir.glob("*.safetensors"))],
            "geometry": geometry.__dict__,
            "max_batch": max_batch,
            "max_context": max_context,
            "dtype": dtype,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0),
            "attention_backend": attention_backend,
        }
        if chunk_attention_backend == "flashinfer":
            compatibility["chunk_attention_backend"] = chunk_attention_backend
        if attention_backend == "flashinfer" or chunk_attention_backend == "flashinfer":
            import importlib.metadata
            compatibility["flashinfer"] = importlib.metadata.version("flashinfer-python")
        # JSON round-trip normalizes tuples for comparison with archive metadata.
        compatibility = json.loads(json.dumps(compatibility))
        self.graphs.materialize(compatibility)
        materialized = time.perf_counter()
        self.chunk_attention = None
        if chunk_attention_backend == "flashinfer":
            from ember.execution.prefill_attention import PagedChunkAttention

            self.chunk_attention = PagedChunkAttention()
        self.graphs.execution.resources.publish_ready()
        ready = time.perf_counter()
        self.startup_seconds = {
            "config_tokenizer": tokenizer_ready - started,
            "model_load": model_ready - tokenizer_ready,
            "kv_cache": cache_ready - model_ready,
            "graph_buffers": graph_buffers_ready - cache_ready,
            "graph_materialize": materialized - graph_buffers_ready,
            "chunk_attention": ready - materialized,
            "total_engine": ready - started,
        }
        self._initial_plan_calls = self.graphs.plan_calls
        self._initial_plan_seconds = self.graphs.plan_seconds
        self._queue: queue.Queue[list[tuple[Request, Future]] | None] = queue.Queue()
        self._futures: dict[str, Future] = {}
        self._stream_sinks: dict[str, tuple[queue.SimpleQueue, int]] = {}
        self._failure: BaseException | None = None
        self._queue_lock = threading.Lock()
        self._planned_batches: dict[int, int] = {}
        self._full_prefill_requests = 0
        self._chunk_prefill_steps = 0
        self._mixed_chunk_decode_steps = 0
        self._chunk_last_request: str | None = None
        self._queued_at: dict[str, float] = {}
        self._sample_times: dict[str, list[float]] = {}
        self.completed_metrics: list[dict] = []
        self._thread = threading.Thread(target=self._work, name="ember-gpu-worker", daemon=True)
        self._thread.start()

    def submit(self, prompt: str, max_new_tokens: int = 32, *,
               stream_sink: queue.SimpleQueue | None = None) -> Future:
        return self.submit_many([prompt], max_new_tokens, stream_sinks=[stream_sink])[0]

    def submit_many(self, prompts: list[str], max_new_tokens: int = 32, *,
                    stream_sinks: list[queue.SimpleQueue | None] | None = None) -> list[Future]:
        """Queue one admission group so a caller can reproduce actual batch execution."""
        if not prompts:
            raise ValueError("prompts must not be empty")
        if stream_sinks is not None and len(stream_sinks) != len(prompts):
            raise ValueError("stream_sinks must match prompts")
        items = []
        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
            request = Request(
                request_id=uuid.uuid4().hex,
                prompt_tokens=tuple(tokens),
                max_new_tokens=max_new_tokens,
                eos_token_id=self.stop_tokens.resolve(self.tokenizer.eos_token_id),
            )
            items.append((request, Future()))
        with self._queue_lock:
            if self._failure is None:
                if stream_sinks is not None:
                    for (request, _), sink in zip(items, stream_sinks):
                        if sink is not None:
                            self._stream_sinks[request.request_id] = (sink, 0)
                if self.profile:
                    queued_at = time.perf_counter()
                    for request, _ in items:
                        self._queued_at[request.request_id] = queued_at
                self._queue.put(items)
            else:
                for _, future in items:
                    future.set_exception(self._failure)
        return [future for _, future in items]

    def generate(self, prompt: str, max_new_tokens: int = 32) -> dict:
        return self.submit(prompt, max_new_tokens).result()

    def generate_stream(self, prompt: str, max_new_tokens: int = 32) -> Iterator[list[int]]:
        """Yield cumulative token IDs as the GPU worker samples them."""
        sink: queue.SimpleQueue = queue.SimpleQueue()
        future = self.submit(prompt, max_new_tokens, stream_sink=sink)
        future.add_done_callback(lambda _: sink.put(None))

        def events() -> Iterator[list[int]]:
            while (tokens := sink.get()) is not None:
                yield list(tokens)
            future.result()

        return events()

    def _publish_tokens(self, request: Request) -> None:
        entry = self._stream_sinks.get(request.request_id)
        if entry is None:
            return
        sink, last_count = entry
        if len(request.generated) > last_count:
            sink.put(tuple(request.generated))
            self._stream_sinks[request.request_id] = (sink, len(request.generated))

    def execution_stats(self) -> dict:
        """Diagnostic counts, intended to be read after submitted futures complete."""
        return {
            "planned_batch_sizes": dict(self._planned_batches),
            "graph_replay_buckets": dict(self.graphs.graph_replay_buckets),
            "eager_batch_sizes": dict(self.graphs.eager_batch_sizes),
            "full_prefill_requests": self._full_prefill_requests,
            "chunk_prefill_steps": self._chunk_prefill_steps,
            "mixed_chunk_decode_steps": self._mixed_chunk_decode_steps,
            "chunk_attention_plan_calls": (
                self.chunk_attention.plan_calls if self.chunk_attention is not None else 0
            ),
            "chunk_attention_plan_seconds": (
                self.chunk_attention.plan_seconds if self.chunk_attention is not None else 0.0
            ),
            "chunk_attention_metadata_seconds": (
                self.chunk_attention.metadata_seconds if self.chunk_attention is not None else 0.0
            ),
            "chunk_attention_tensor_seconds": (
                self.chunk_attention.tensor_seconds if self.chunk_attention is not None else 0.0
            ),
            "chunk_attention_wrapper_plan_seconds": (
                self.chunk_attention.wrapper_plan_seconds if self.chunk_attention is not None else 0.0
            ),
        }

    def profile_report(self) -> dict:
        if not self.profile:
            raise RuntimeError("Engine was not started with profile=True")
        return {
            "startup_seconds": self.startup_seconds,
            "graph_materialize_seconds": dict(self.graphs.materialize_seconds),
            "initial_flashinfer_plan_calls": self._initial_plan_calls,
            "initial_flashinfer_plan_seconds": self._initial_plan_seconds,
            "runtime_flashinfer_plan_calls": self.graphs.plan_calls - self._initial_plan_calls,
            "runtime_flashinfer_plan_seconds": self.graphs.plan_seconds - self._initial_plan_seconds,
            "chunk_attention_plan_seconds": (
                self.chunk_attention.plan_seconds if self.chunk_attention is not None else 0.0
            ),
            "requests": list(self.completed_metrics),
            "graph_steps": list(self.graphs.execute_records),
            "execution": self.execution_stats(),
            "cuda_allocated_bytes": torch.cuda.memory_allocated(),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def _admit(self, item: tuple[Request, Future]) -> None:
        request, future = item
        try:
            self.scheduler.submit(request)
        except Exception as exc:
            self._stream_sinks.pop(request.request_id, None)
            future.set_exception(exc)
        else:
            self._futures[request.request_id] = future

    def _deliver_completed(self, completed: list[Request]) -> None:
        for request in completed:
            if self.profile:
                times = self._sample_times.pop(request.request_id)
                queued_at = self._queued_at.pop(request.request_id)
                self.completed_metrics.append({
                    "request_id": request.request_id,
                    "prompt_tokens": len(request.prompt_tokens),
                    "generated_tokens": len(request.generated),
                    "ttft_seconds": times[0] - queued_at,
                    "token_intervals_seconds": [b - a for a, b in zip(times, times[1:])],
                    "total_seconds": time.perf_counter() - queued_at,
                })
            tokens = request.generated
            self._stream_sinks.pop(request.request_id, None)
            self._futures.pop(request.request_id).set_result({
                "request_id": request.request_id,
                "text": self.tokenizer.decode(tokens, skip_special_tokens=True),
                "token_ids": tokens,
            })

    def _work(self) -> None:
        while True:
            if not self.scheduler.has_work:
                item = self._queue.get()
                if item is None:
                    return
                for member in item:
                    self._admit(member)
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    return
                for member in item:
                    self._admit(member)
            if not self.scheduler.has_work:
                continue
            try:
                plan = self.scheduler.plan()
                if plan.copies:
                    self.cache.copy_pages(plan.copies)
                    torch.cuda.current_stream().synchronize()
                    self.scheduler.complete_copies(plan.copies)
                    plan = StepPlan(plan.tasks)
                if not plan.tasks:
                    raise RuntimeError("scheduler has work but cannot admit any request")
                if self.full_prefill:
                    fresh = [task for task in plan.tasks if task.position == 0 and not self.scheduler.get(task.request_id).generated]
                    if fresh:
                        for task in fresh:
                            if not self.scheduler.is_active(task.request_id):
                                continue
                            request = self.scheduler.get(task.request_id)
                            slots = self.scheduler.full_prefill_slots(task.request_id)
                            token_ids = torch.tensor(request.prompt_tokens, device="cuda", dtype=torch.long)
                            slot_ids = torch.tensor(slots, device="cuda", dtype=torch.long)
                            with torch.inference_mode():
                                sampled = int(self.model.prefill(token_ids, slot_ids, self.cache).argmax().item())
                            if self.profile:
                                self._sample_times.setdefault(task.request_id, []).append(time.perf_counter())
                            completed = self.scheduler.complete_full_prefill(task.request_id, sampled)
                            self._publish_tokens(request)
                            self._full_prefill_requests += 1
                            self._deliver_completed(completed)
                        continue
                if self.prefill_chunk_size is not None:
                    prefill_tasks = [
                        task for task in plan.tasks
                        if task.position < self.scheduler._prefill_end(self.scheduler.get(task.request_id))
                    ]
                    if prefill_tasks:
                        ids = [task.request_id for task in prefill_tasks]
                        request_id = next_chunk_request(ids, self._chunk_last_request)
                        self._chunk_last_request = request_id
                        chunk = self.scheduler.plan_chunk(request_id, self.prefill_chunk_size)
                        request = self.scheduler.get(request_id)
                        token_ids = torch.tensor(chunk.token_ids, device="cuda", dtype=torch.long)
                        slot_ids = torch.tensor(chunk.write_slots, device="cuda", dtype=torch.long)
                        past_slots = torch.tensor(chunk.past_slots, device="cuda", dtype=torch.long)
                        if self.chunk_attention is not None:
                            config = self.model.config
                            self.chunk_attention.plan(
                                past_slots=chunk.past_slots, write_slots=chunk.write_slots,
                                blocks=request.blocks, page_size=self.cache.geometry.block_size,
                                num_qo_heads=config.num_attention_heads,
                                num_kv_heads=config.num_key_value_heads,
                                head_dim=config.head_dim, dtype=self.cache.key.dtype,
                            )
                        with torch.inference_mode():
                            logits = self.model.prefill_chunk(
                                token_ids, slot_ids, past_slots, self.cache, sample=chunk.sample,
                                prefill_attention=self.chunk_attention,
                            )
                            sampled = int(logits.argmax().item()) if logits is not None else None
                        if self.profile and sampled is not None:
                            self._sample_times.setdefault(request_id, []).append(time.perf_counter())
                        completed = self.scheduler.complete_chunk(chunk, sampled)
                        self._publish_tokens(request)
                        self._chunk_prefill_steps += 1
                        self._deliver_completed(completed)
                        prefill_ids = set(ids)
                        plan = StepPlan(tuple(
                            task for task in plan.tasks if task.request_id not in prefill_ids
                        ))
                        if not plan.tasks:
                            continue
                        self._mixed_chunk_decode_steps += 1
                batch_size = len(plan.tasks)
                self._planned_batches[batch_size] = self._planned_batches.get(batch_size, 0) + 1
                decode_only = all(
                    task.position >= len(self.scheduler.get(task.request_id).prompt_tokens)
                    for task in plan.tasks
                )
                samples = self.graphs.execute(
                    plan, use_graph=decode_only or self.graph_prefill,
                )
                if self.profile:
                    sampled_at = time.perf_counter()
                    for request_id in samples:
                        self._sample_times.setdefault(request_id, []).append(sampled_at)
                sampled_requests = [self.scheduler.get(task.request_id)
                                    for task in plan.tasks if task.sample]
                completed = self.scheduler.complete(plan, samples)
                for request in sampled_requests:
                    self._publish_tokens(request)
                self._deliver_completed(completed)
            except BaseException as exc:
                with self._queue_lock:
                    self._failure = exc
                    for future in self._futures.values():
                        future.set_exception(exc)
                    self._futures.clear()
                    self._stream_sinks.clear()
                    self._queued_at.clear()
                    self._sample_times.clear()
                    while True:
                        try:
                            queued = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if queued is not None:
                            for _, future in queued:
                                future.set_exception(exc)
                return

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10)
