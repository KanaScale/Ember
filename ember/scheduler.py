"""Continuous batching over a paged KV cache.

The default path processes one token per step. Optional full-prompt and chunked
paths advance requests over the same page allocation before decode.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from math import ceil

from .kv_cache import BlockAllocator


@dataclass
class Request:
    request_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | None = None
    generated: list[int] = field(default_factory=list)
    processed: int = 0
    blocks: tuple[int, ...] = ()
    finished: bool = False

    def __post_init__(self) -> None:
        if not self.prompt_tokens:
            raise ValueError("prompt must contain at least one token")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

    @property
    def capacity_tokens(self) -> int:
        # The final emitted token never needs to enter the KV cache.
        return len(self.prompt_tokens) + self.max_new_tokens - 1


@dataclass(frozen=True)
class TokenTask:
    request_id: str
    token_id: int
    position: int
    write_slot: int
    context_slots: tuple[int, ...]
    context_length: int
    sample: bool


@dataclass(frozen=True)
class StepPlan:
    tasks: tuple[TokenTask, ...]


@dataclass(frozen=True)
class ChunkPlan:
    request_id: str
    start: int
    token_ids: tuple[int, ...]
    write_slots: tuple[int, ...]
    past_slots: tuple[int, ...]
    sample: bool


def next_chunk_request(request_ids: list[str], last_request: str | None) -> str:
    """Rotate prefill work so one long prompt cannot consume every worker turn."""
    if not request_ids:
        raise ValueError("no prompt request is ready for chunk prefill")
    if last_request in request_ids:
        return request_ids[(request_ids.index(last_request) + 1) % len(request_ids)]
    return request_ids[0]


class Scheduler:
    def __init__(self, *, max_batch: int, max_context: int, block_size: int, num_blocks: int):
        if min(max_batch, max_context, block_size) < 1:
            raise ValueError("batch, context and block size must be positive")
        self.max_batch = max_batch
        self.max_context = max_context
        self.block_size = block_size
        self.blocks = BlockAllocator(num_blocks)
        self._pending: deque[Request] = deque()
        self._active: OrderedDict[str, Request] = OrderedDict()
        self._all: dict[str, Request] = {}

    def submit(self, request: Request) -> None:
        if request.request_id in self._all:
            raise ValueError(f"duplicate request id: {request.request_id}")
        if request.capacity_tokens > self.max_context:
            raise ValueError("request exceeds max_context")
        if ceil(request.capacity_tokens / self.block_size) > self.blocks.free_count + sum(
            len(r.blocks) for r in self._active.values()
        ):
            raise ValueError("request can never fit in the KV cache")
        self._all[request.request_id] = request
        self._pending.append(request)

    @property
    def has_work(self) -> bool:
        return bool(self._pending or self._active)

    def get(self, request_id: str) -> Request:
        return self._all[request_id]

    def _admit(self) -> None:
        # Preserve FIFO order; a request waiting for blocks is not bypassed.
        while self._pending and len(self._active) < self.max_batch:
            request = self._pending[0]
            count = ceil(request.capacity_tokens / self.block_size)
            blocks = self.blocks.reserve(request.request_id, count)
            if blocks is None:
                break
            self._pending.popleft()
            request.blocks = blocks
            self._active[request.request_id] = request

    def _slot(self, request: Request, position: int) -> int:
        page, offset = divmod(position, self.block_size)
        return request.blocks[page] * self.block_size + offset

    def plan(self) -> StepPlan:
        self._admit()
        tasks = []
        for request in self._active.values():
            position = request.processed
            if position < len(request.prompt_tokens):
                token_id = request.prompt_tokens[position]
                sample = position == len(request.prompt_tokens) - 1
            else:
                token_id = request.generated[-1]
                sample = True
            context_length = position + 1
            slots = tuple(self._slot(request, p) for p in range(context_length))
            tasks.append(
                TokenTask(
                    request_id=request.request_id,
                    token_id=token_id,
                    position=position,
                    write_slot=slots[-1],
                    context_slots=slots,
                    context_length=context_length,
                    sample=sample,
                )
            )
        return StepPlan(tuple(tasks))

    def complete(self, plan: StepPlan, sampled_tokens: dict[str, int]) -> list[Request]:
        expected = {task.request_id for task in plan.tasks if task.sample}
        if set(sampled_tokens) != expected:
            raise ValueError(f"sampled tokens mismatch: expected {expected}, got {set(sampled_tokens)}")
        completed: list[Request] = []
        for task in plan.tasks:
            request = self._active[task.request_id]
            if request.processed != task.position:
                raise RuntimeError("stale step plan")
            request.processed += 1
            if task.sample:
                token = sampled_tokens[task.request_id]
                request.generated.append(token)
                request.finished = (
                    len(request.generated) >= request.max_new_tokens
                    or token == request.eos_token_id
                )
            if request.finished:
                self.blocks.release(request.request_id)
                del self._active[request.request_id]
                del self._all[request.request_id]
                completed.append(request)
        return completed

    def full_prefill_slots(self, request_id: str) -> tuple[int, ...]:
        request = self._active[request_id]
        if request.processed != 0:
            raise ValueError("full prefill requires an unprocessed request")
        return tuple(self._slot(request, position) for position in range(len(request.prompt_tokens)))

    def plan_chunk(self, request_id: str, limit: int) -> ChunkPlan:
        if limit < 1:
            raise ValueError("chunk limit must be positive")
        request = self._active[request_id]
        start = request.processed
        if start >= len(request.prompt_tokens) or request.generated:
            raise ValueError("request has no prompt tokens left")
        end = min(start + limit, len(request.prompt_tokens))
        return ChunkPlan(
            request_id=request_id,
            start=start,
            token_ids=request.prompt_tokens[start:end],
            write_slots=tuple(self._slot(request, position) for position in range(start, end)),
            past_slots=tuple(self._slot(request, position) for position in range(start)),
            sample=end == len(request.prompt_tokens),
        )

    def complete_chunk(self, chunk: ChunkPlan, sampled_token: int | None) -> list[Request]:
        request = self._active[chunk.request_id]
        if request.processed != chunk.start:
            raise RuntimeError("stale chunk plan")
        if not chunk.token_ids or chunk.start + len(chunk.token_ids) > len(request.prompt_tokens):
            raise ValueError("invalid chunk length")
        if chunk.sample != (chunk.start + len(chunk.token_ids) == len(request.prompt_tokens)):
            raise ValueError("chunk sampling boundary differs from prompt end")
        if chunk.sample != (sampled_token is not None):
            raise ValueError("sampled token required only for final chunk")
        request.processed += len(chunk.token_ids)
        if sampled_token is None:
            return []
        request.generated.append(sampled_token)
        request.finished = (
            request.max_new_tokens == 1 or sampled_token == request.eos_token_id
        )
        if request.finished:
            self.blocks.release(chunk.request_id)
            del self._active[chunk.request_id]
            del self._all[chunk.request_id]
            return [request]
        return []

    def complete_full_prefill(self, request_id: str, sampled_token: int) -> list[Request]:
        request = self._active[request_id]
        if request.processed != 0:
            raise ValueError("full prefill requires an unprocessed request")
        request.processed = len(request.prompt_tokens)
        request.generated.append(sampled_token)
        request.finished = (
            request.max_new_tokens == 1 or sampled_token == request.eos_token_id
        )
        if request.finished:
            self.blocks.release(request_id)
            del self._active[request_id]
            del self._all[request_id]
            return [request]
        return []
