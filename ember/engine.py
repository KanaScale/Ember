"""Single GPU worker: tokenize, schedule, execute, and complete requests."""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import uuid
from concurrent.futures import Future
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .graph_manager import GraphManager, Mode
from .kv_cache import CacheGeometry, PagedKVStore
from .models.qwen3 import Qwen3Config, load_qwen3
from .scheduler import Request, Scheduler


class Engine:
    def __init__(
        self, model_dir: str | Path, *, mode: Mode = "eager", archive: str | Path | None = None,
        max_batch: int = 4, max_context: int = 256, block_size: int = 16,
        num_blocks: int = 128, dtype: str = "bfloat16",
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("Ember requires one CUDA GPU")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("this prototype requires exactly one visible CUDA GPU")
        if dtype not in ("bfloat16", "float16"):
            raise ValueError("dtype must be bfloat16 or float16")
        self.model_dir = Path(model_dir).resolve()
        config = Qwen3Config.from_directory(self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), trust_remote_code=False, use_fast=True,
        )
        model_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = load_qwen3(self.model_dir, dtype=model_dtype)
        geometry = CacheGeometry(
            config.num_hidden_layers, num_blocks, block_size,
            config.num_key_value_heads, config.head_dim,
        )
        self.cache = PagedKVStore(geometry, device="cuda", dtype=model_dtype)
        self.scheduler = Scheduler(
            max_batch=max_batch, max_context=max_context,
            block_size=block_size, num_blocks=num_blocks,
        )
        self.graphs = GraphManager(
            self.model, self.cache, max_batch=max_batch, max_context=max_context,
            mode=mode, archive=archive,
        )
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
        }
        # JSON round-trip normalizes tuples for comparison with archive metadata.
        compatibility = json.loads(json.dumps(compatibility))
        self.graphs.materialize(compatibility)
        self._queue: queue.Queue[tuple[Request, Future] | None] = queue.Queue()
        self._futures: dict[str, Future] = {}
        self._failure: BaseException | None = None
        self._queue_lock = threading.Lock()
        self._thread = threading.Thread(target=self._work, name="ember-gpu-worker", daemon=True)
        self._thread.start()

    def submit(self, prompt: str, max_new_tokens: int = 32) -> Future:
        tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        request = Request(
            request_id=uuid.uuid4().hex,
            prompt_tokens=tuple(tokens),
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        future: Future = Future()
        with self._queue_lock:
            if self._failure is None:
                self._queue.put((request, future))
            else:
                future.set_exception(self._failure)
        return future

    def generate(self, prompt: str, max_new_tokens: int = 32) -> dict:
        return self.submit(prompt, max_new_tokens).result()

    def _admit(self, item: tuple[Request, Future]) -> None:
        request, future = item
        try:
            self.scheduler.submit(request)
        except Exception as exc:
            future.set_exception(exc)
        else:
            self._futures[request.request_id] = future

    def _work(self) -> None:
        while True:
            if not self.scheduler.has_work:
                item = self._queue.get()
                if item is None:
                    return
                self._admit(item)
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    return
                self._admit(item)
            if not self.scheduler.has_work:
                continue
            try:
                plan = self.scheduler.plan()
                if not plan.tasks:
                    raise RuntimeError("scheduler has work but cannot admit any request")
                decode_only = all(
                    task.position >= len(self.scheduler.get(task.request_id).prompt_tokens)
                    for task in plan.tasks
                )
                samples = self.graphs.execute(plan, use_graph=decode_only)
                completed = self.scheduler.complete(plan, samples)
                for request in completed:
                    tokens = request.generated
                    self._futures.pop(request.request_id).set_result({
                        "request_id": request.request_id,
                        "text": self.tokenizer.decode(tokens, skip_special_tokens=True),
                        "token_ids": tokens,
                    })
            except BaseException as exc:
                with self._queue_lock:
                    self._failure = exc
                    for future in self._futures.values():
                        future.set_exception(exc)
                    self._futures.clear()
                    while True:
                        try:
                            queued = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if queued is not None:
                            queued[1].set_exception(exc)
                return

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10)
