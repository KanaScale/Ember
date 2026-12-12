"""Continuous batching over a paged KV cache.

The default path processes one token per step. Optional full-prompt and chunked
paths advance requests over the same page allocation before decode.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from math import ceil

from .kv_cache import BlockAllocator
from .prefix_cache import PrefixCache
from .generation import token_tuple


@dataclass(frozen=True)
class DeviceToken:
    """A token produced by the preceding ordered decode, in a worker relay slot."""
    slot: int
    ticket: int = -1


def host_token(token):
    return 0 if isinstance(token, DeviceToken) else token


@dataclass
class Request:
    request_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int
    eos_token_id: int | tuple[int, ...] | None = None
    generated: list[int | DeviceToken] = field(default_factory=list)
    processed: int = 0
    blocks: tuple[int, ...] = ()
    finished: bool = False
    device_token: DeviceToken | None = field(default=None, repr=False)
    eos_token_ids: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.eos_token_ids = token_tuple(self.eos_token_id)
        if not self.prompt_tokens:
            raise ValueError("prompt must contain at least one token")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

    @property
    def capacity_tokens(self) -> int:
        # The final emitted token never needs to enter the KV cache.
        return len(self.prompt_tokens) + self.max_new_tokens - 1

    @property
    def token_pending(self):
        return bool(self.generated) and isinstance(self.generated[-1], DeviceToken)


@dataclass(frozen=True)
class TokenTask:
    request_id: str
    token_id: int | DeviceToken
    position: int
    write_slot: int
    context_slots: tuple[int, ...]
    context_length: int
    sample: bool
    context_blocks: tuple[int, ...] | None = None


@dataclass(frozen=True)
class PageCopy:
    source: int
    destination: int
    tokens: int


@dataclass(frozen=True)
class StepPlan:
    tasks: tuple[TokenTask, ...]
    copies: tuple[PageCopy, ...] = ()


@dataclass(frozen=True)
class ChunkPlan:
    request_id: str
    start: int
    token_ids: tuple[int, ...]
    write_slots: tuple[int, ...]
    past_slots: tuple[int, ...]
    sample: bool


@dataclass(frozen=True)
class IterationPlan:
    decode: StepPlan
    prefills: tuple[ChunkPlan, ...]
    copies: tuple[PageCopy, ...] = ()

    @property
    def token_count(self):
        return len(self.decode.tasks) + sum(len(c.token_ids) for c in self.prefills)


def next_chunk_request(request_ids: list[str], last_request: str | None) -> str:
    """Rotate prefill work so one long prompt cannot consume every worker turn."""
    if not request_ids:
        raise ValueError("no prompt request is ready for chunk prefill")
    if last_request in request_ids:
        return request_ids[(request_ids.index(last_request) + 1) % len(request_ids)]
    return request_ids[0]


class Scheduler:
    def __init__(self, *, max_batch: int, max_context: int, block_size: int, num_blocks: int,
                 paged_context: bool = False):
        if min(max_batch, max_context, block_size) < 1:
            raise ValueError("batch, context and block size must be positive")
        self.max_batch = max_batch
        self.max_context = max_context
        self.block_size = block_size
        self.paged_context = paged_context
        self.blocks = BlockAllocator(num_blocks)
        self.prefix = PrefixCache(self.blocks, block_size)
        self._copies = []
        self.cow_copies = 0
        self._pending: deque[Request] = deque()
        self._active: OrderedDict[str, Request] = OrderedDict()
        self._all: dict[str, Request] = {}
        self._chunk_last = None
        self._prefix_generation = 0
        self.preemptions = 0
        self.admission_deferrals = 0
        self._relay_ticket = -1

    def configure_budget(self, tracker, max_groups):
        self.blocks.configure_residency(tracker,max_groups)
        self.prefix.enable_group_reclamation()

    def _admission_fits(self, request, matched, shared):
        required = ceil(request.capacity_tokens/self.block_size)
        completed = list(shared[:matched//self.block_size])
        for active in self._active.values():
            required += ceil(active.capacity_tokens/self.block_size)
            completed.extend(active.blocks[:active.processed//self.block_size])
        required -= len(completed)-len(set(completed))
        # One transient source page can overlap its COW destination before completion.
        required += bool(self._active)
        return required <= self.blocks.physical_capacity

    def _evict_prefix(self):
        if self.prefix.groups is not None and self.prefix.evict_physical_group():
            return True
        return self.prefix.evict_one()

    def submit(self, request: Request) -> None:
        if request.request_id in self._all:
            raise ValueError(f"duplicate request id: {request.request_id}")
        if request.capacity_tokens > self.max_context:
            raise ValueError("request exceeds max_context")
        if ceil(request.capacity_tokens / self.block_size) > self.blocks.capacity:
            raise ValueError("request can never fit in the KV cache")
        if self.blocks.physical_capacity is not None and ceil(request.capacity_tokens/self.block_size) > self.blocks.physical_capacity:
            raise ValueError('request exceeds physical KV budget')
        self._all[request.request_id] = request
        self._pending.append(request)

    @property
    def has_work(self) -> bool:
        return bool(self._pending or self._active)

    def get(self, request_id: str) -> Request:
        return self._all[request_id]

    def decode_lookahead_groups(self):
        # Budgeted allocator only. Logical page/COW/chunk decisions stay lazy.
        if self.blocks.physical_capacity is None:
            return ()
        pages = sum(max(0, ceil(min(r.capacity_tokens, r.processed + 64) / self.block_size)
                        - len(r.blocks)) for r in self._active.values())
        return self.blocks._free.lookahead_groups(pages)

    def _admit(self) -> None:
        # Preserve FIFO order; a request waiting for blocks is not bypassed.
        while self._pending and len(self._active) < self.max_batch:
            request = self._pending[0]
            history = request.prompt_tokens + tuple(request.generated)
            budgeted = self.blocks.physical_capacity is not None
            matched, shared = self.prefix.match(history,record=not budgeted)
            if budgeted:
                if not self._admission_fits(request,matched,shared):
                    self.admission_deferrals += 1
                    break
                if matched:
                    self.prefix.hits += 1
                    self.prefix.hit_tokens += matched
            if shared:
                self.blocks.attach(request.request_id, shared)
                blocks = shared
                request.processed = matched
            else:
                while not self.blocks.free_count and self._evict_prefix():
                    pass
                blocks = self.blocks.reserve(request.request_id, 1)
                if blocks is None:
                    break
            self._pending.popleft()
            request.blocks = blocks
            self._active[request.request_id] = request

    def _slot(self, request: Request, position: int) -> int:
        page, offset = divmod(position, self.block_size)
        return request.blocks[page] * self.block_size + offset

    def is_active(self, request_id):
        return request_id in self._active

    def _publish_prefix(self, request):
        history = request.prompt_tokens + tuple(request.generated)
        self.prefix.publish(history[:request.processed], request.blocks)

    def _refresh_prefill_prefixes(self):
        # Publications follow completed work or group-confirmed queue receipts.
        # The overlap worker fences prior writes before any subsequent KV access.
        # Decode never rematches, and an unchanged tree needs no new lookup.
        if self._prefix_generation == self.prefix.generation:
            return
        self._prefix_generation = self.prefix.generation
        for request in self._active.values():
            if request.processed >= self._prefill_end(request):
                continue
            history = request.prompt_tokens + tuple(request.generated)
            matched, shared = self.prefix.match(history, after=request.processed)
            if matched > request.processed:
                self.blocks.replace(request.request_id, shared)
                request.blocks, request.processed = shared, matched

    def complete_copies(self, copies):
        for copy in copies:
            self.blocks.drop(copy.source)

    def _take_copies(self):
        copies, self._copies = tuple(self._copies), []
        return copies

    def _ensure(self, request, end, protected):
        count = ceil(end / self.block_size)
        page, offset = divmod(request.processed, self.block_size)
        def needs_copy():
            return offset and page < len(request.blocks) and self.blocks.references[request.blocks[page]] > 1
        while max(0, count - len(request.blocks)) + bool(needs_copy()) > self.blocks.free_count:
            if self._evict_prefix():
                continue
            victim = next((r for r in reversed(self._active.values())
                           if r is not request and r.request_id not in protected and not r.token_pending), None)
            if victim is None:
                return False
            # Recompute retains generated tokens; cached pages are evicted before
            # active KV, so publishing a victim here would immediately evict it.
            self.blocks.release(victim.request_id)
            del self._active[victim.request_id]
            victim.blocks, victim.processed = (), 0
            self._pending.append(victim)
            self.preemptions += 1
        request.blocks = self.blocks.grow(request.request_id, count)
        if needs_copy():
            source, destination = self.blocks.copy_on_write(request.request_id, page)
            request.blocks = self.blocks.blocks_for(request.request_id)
            self._copies.append(PageCopy(source, destination, offset))
            self.cow_copies += 1
        return True

    @staticmethod
    def _prefill_end(request):
        # A retracted request rebuilds committed history without sampling again.
        return len(request.prompt_tokens) + max(0, len(request.generated) - 1)

    def _task(self, request):
        position = request.processed
        prompt = request.prompt_tokens
        token = prompt[position] if position < len(prompt) else request.generated[position - len(prompt)]
        # CPU result collection (including an intervening prefill) does not
        # invalidate the GPU value. Only a later write to its ring bank does.
        if (request.device_token is not None and position == len(prompt) + len(request.generated) - 1
                and request.device_token.ticket >= self._relay_ticket - 1):
            token = request.device_token
        blocks = request.blocks[:position // self.block_size + 1] if self.paged_context else None
        slots = () if self.paged_context else tuple(self._slot(request, p) for p in range(position + 1))
        return TokenTask(request.request_id, token, position, self._slot(request, position), slots,
                         position + 1, position == len(prompt) + len(request.generated) - 1, blocks)

    def plan(self) -> StepPlan:
        self._admit()
        tasks, protected = [], set()
        for request in list(self._active.values()):
            if not self.is_active(request.request_id) or len(request.generated) >= request.max_new_tokens:
                continue
            if self._ensure(request, request.processed + 1, protected):
                tasks.append(self._task(request))
                protected.add(request.request_id)
        return StepPlan(tuple(tasks), self._take_copies())

    def plan_iteration(self, *, token_budget, chunk_size, coalesce_tokens=0, mixed_prefill_tokens=0,
                       batch_token_budget=0):
        """Decode first, then fair chunks; optionally budget mixed prefill separately.

        All allocations finish before dispatch. Selected pages cannot be evicted
        until this iteration completes; every rank receives the same slot plan.
        """
        if token_budget < 1 or chunk_size < 1:
            raise ValueError("iteration token budget and chunk size must be positive")
        self._admit()
        self._refresh_prefill_prefixes()
        protected, tasks, chunks = set(), [], []
        producing = set()
        requests = list(self._active.values())
        decode = [r for r in requests if r.processed >= self._prefill_end(r)
                  and len(r.generated) < r.max_new_tokens]
        prefills = [r for r in requests if r.processed < self._prefill_end(r)]
        # Only combine work already admitted; never wait for a larger batch.
        # The default keeps the shared budget while any decode is ready.
        if batch_token_budget:
            token_budget = batch_token_budget
        elif not decode:
            token_budget = max(token_budget, coalesce_tokens)
        ids = [r.request_id for r in prefills]
        if ids and not batch_token_budget:
            first = ids.index(next_chunk_request(ids, self._chunk_last))
            prefills = prefills[first:] + prefills[:first]
        for request in decode:
            if not token_budget:
                break
            if self.is_active(request.request_id) and self._ensure(request, request.processed + 1, protected):
                tasks.append(self._task(request))
                protected.add(request.request_id)
                token_budget -= 1
        if decode and mixed_prefill_tokens and not batch_token_budget:
            # Decode rows have already been selected and protected. Their
            # separate execution storage does not consume the prefill budget.
            token_budget = mixed_prefill_tokens
        for request in prefills:
            if not token_budget:
                break
            if not self.is_active(request.request_id):
                continue
            # Packed mode spends the remaining batch budget on the oldest
            # unfinished prompt, rather than capping each request at chunk_size.
            limit = token_budget if batch_token_budget else chunk_size
            # Completed pages identify the causal context. The pending window
            # includes the current page's prefix, before any private COW copy.
            # Final prompt tokens still run independently to produce logits.
            key = None
            if not request.generated and request.processed < len(request.prompt_tokens) - 1:
                page = request.processed // self.block_size
                key = (request.processed, request.blocks[:page],
                       request.prompt_tokens[page * self.block_size:
                                             request.processed + limit])
                if key in producing:
                    continue
            if not self._ensure(request, request.processed + 1, protected):
                continue
            # Do not evict other requests merely to fill a large prefill chunk.
            available = (len(request.blocks) + self.blocks.free_count) * self.block_size - request.processed
            chunk = self.plan_chunk(request.request_id, min(limit, token_budget, available))
            chunks.append(chunk)
            # Only promise content that complete_chunk will actually publish.
            # The selected producer is protected until the serial worker ends;
            # next iteration consumes it through the existing prefix refresh.
            if key is not None and (chunk.sample or
                    (chunk.start + len(chunk.token_ids)) % self.block_size == 0):
                producing.add(key)
            protected.add(request.request_id)
            self._chunk_last = request.request_id
            token_budget -= len(chunk.token_ids)
        return IterationPlan(StepPlan(tuple(tasks)), tuple(chunks), self._take_copies())

    def submit_decode(self, plan: StepPlan, ticket: int, *, offset=0,
                      slot_by_request=None, slot_stride=None) -> StepPlan:
        """Advance scheduled positions; output values remain unpublished futures.

        A just-resolved EOS can retire a row in the already-accepted successor.
        Such a row still executes under the worker fence, but has no new result.
        """
        self.complete_copies(plan.copies)
        self._relay_ticket = ticket
        pending = []
        for row, task in enumerate(plan.tasks):
            request = self._active.get(task.request_id)
            if request is None:
                continue
            request.processed = task.position + 1
            slot = (slot_by_request[task.request_id] if slot_by_request is not None
                    else offset + row)
            token = DeviceToken((ticket % 2) * (slot_stride or self.max_batch) + slot, ticket)
            request.device_token = token
            request.generated.append(token)
            pending.append(task)
        return StepPlan(tuple(pending))

    def submit_prefill(self, chunks, ticket, *, offset=0):
        # The first sample has the same completion index as a token-wise final
        # prompt step. Reuse the existing EOS/length/retirement protocol.
        plan = StepPlan(tuple(TokenTask(c.request_id, c.token_ids[-1],
            c.start+len(c.token_ids)-1, c.write_slots[-1], (), c.start+len(c.token_ids), True)
            for c in chunks if c.sample))
        return self.submit_decode(plan, ticket, offset=offset)

    def resolve_decode(self, plan: StepPlan, sampled_tokens):
        sampled, completed = {}, []
        for task in plan.tasks:
            request = self._active[task.request_id]
            index = task.position - len(request.prompt_tokens) + 1
            token = sampled_tokens[task.request_id]
            request.generated[index] = token
            request.finished = index + 1 == request.max_new_tokens or token in request.eos_token_ids
            sampled[task.request_id] = request
            if request.processed == len(request.prompt_tokens) or request.finished:
                # Only this completed step's context is valid for publication.
                history = request.prompt_tokens + tuple(request.generated)
                self.prefix.publish(history[:task.position+1], request.blocks)
            if request.finished:
                self.blocks.release(request.request_id)
                del self._active[request.request_id]
                del self._all[request.request_id]
                completed.append(request)
        return sampled, completed

    def complete(self, plan: StepPlan, sampled_tokens: dict[str, int]) -> list[Request]:
        # The engine owns one outstanding plan; completion consumes that plan.
        # Missing sampled tokens still fail at the required dictionary lookup.
        self.complete_copies(plan.copies)
        completed: list[Request] = []
        for task in plan.tasks:
            request = self._active[task.request_id]
            request.processed += 1
            if task.sample:
                token = sampled_tokens[task.request_id]
                request.generated.append(token)
                request.finished = (
                    len(request.generated) >= request.max_new_tokens
                    or token in request.eos_token_ids
                )
            if request.processed == len(request.prompt_tokens) or request.finished:
                self._publish_prefix(request)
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
        if not self._ensure(request, len(request.prompt_tokens), set()):
            raise RuntimeError("full prompt cannot fit in KV storage")
        return tuple(self._slot(request, position) for position in range(len(request.prompt_tokens)))

    def plan_chunk(self, request_id: str, limit: int) -> ChunkPlan:
        if limit < 1:
            raise ValueError("chunk limit must be positive")
        request = self._active[request_id]
        start = request.processed
        target = self._prefill_end(request)
        if start >= target:
            raise ValueError("request has no prefill tokens left")
        available = (len(request.blocks) + self.blocks.free_count) * self.block_size
        end = min(start + limit, target, available)
        if end <= start:
            raise RuntimeError("plan must grant a KV page before chunking")
        request.blocks = self.blocks.grow(request_id, ceil(end / self.block_size))
        history = request.prompt_tokens + tuple(request.generated)
        return ChunkPlan(
            request_id=request_id,
            start=start,
            token_ids=history[start:end],
            write_slots=tuple(self._slot(request, position) for position in range(start, end)),
            past_slots=tuple(self._slot(request, position) for position in range(start)),
            sample=not request.generated and end == len(request.prompt_tokens),
        )

    def complete_chunk(self, chunk: ChunkPlan, sampled_token: int | None) -> list[Request]:
        request = self._active[chunk.request_id]
        if chunk.sample != (sampled_token is not None):
            raise ValueError("sampled token required only for final chunk")
        request.processed += len(chunk.token_ids)
        if chunk.sample or request.processed % self.block_size == 0:
            self._publish_prefix(request)
        if sampled_token is None:
            return []
        request.generated.append(sampled_token)
        request.finished = (
            request.max_new_tokens == 1 or sampled_token in request.eos_token_ids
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
        self._publish_prefix(request)
        request.generated.append(sampled_token)
        request.finished = (
            request.max_new_tokens == 1 or sampled_token in request.eos_token_ids
        )
        if request.finished:
            self.blocks.release(request_id)
            del self._active[request_id]
            del self._all[request_id]
            return [request]
        return []
