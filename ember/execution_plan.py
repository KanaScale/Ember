"""Stable execution resources shared by eager, capture and restored graphs.

This layer selects kernels, owns input/attention storage and prepares step data.
It does not import Foundry, read archives, or control capture/restore lifetimes.
"""
from dataclasses import dataclass
import time
import torch
from .scheduler import StepPlan

def pack_step_inputs(array, batch, max_context, plan, *, dense_context):
    """Fill persistent host storage, resetting inactive rows on bucket reuse."""
    count = batch * (4 + max_context) if dense_context else batch * 4
    array[:count] = 0
    array[3 * batch:4 * batch] = 1
    for row, task in enumerate(plan.tasks):
        array[row] = task.token_id
        array[batch + row] = task.position
        array[2 * batch + row] = task.write_slot
        array[3 * batch + row] = task.context_length
        if dense_context:
            start = 4 * batch + row * max_context
            array[start:start + task.context_length] = task.context_slots
    return count


@dataclass
class GraphEntry:
    batch: int
    token_ids: torch.Tensor
    positions: torch.Tensor
    write_slots: torch.Tensor
    context_slots: torch.Tensor
    context_lengths: torch.Tensor
    input_host: torch.Tensor | None = None
    input_device: torch.Tensor | None = None
    input_array: object | None = None
    input_ready: object | None = None
    input_in_flight: bool = False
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


class DecodeExecutionPlan:
    def __init__(self, model, cache, *, max_context, attention_backend="torch",
                 input_staging=False, native_decode=False, profile=False, resource_providers=()):
        self.model, self.cache = model, cache
        self.max_context, self.attention_backend = max_context, attention_backend
        self.input_staging, self.native_decode = input_staging, native_decode
        self.profile = profile
        self.resource_providers = tuple(resource_providers)
        self.plan_calls = 0
        self.plan_seconds = 0.0

    def _allocate(self, batch: int, *, decode_bucket: bool = True) -> GraphEntry:
        entry = GraphEntry(
            batch=batch,
            token_ids=torch.zeros(batch, device="cuda", dtype=torch.long),
            positions=torch.zeros(batch, device="cuda", dtype=torch.long),
            write_slots=torch.zeros(batch, device="cuda", dtype=torch.long),
            context_slots=torch.zeros((batch, self.max_context), device="cuda", dtype=torch.long),
            context_lengths=torch.ones(batch, device="cuda", dtype=torch.long),
        )
        if self.input_staging:
            entry.input_host = torch.empty(batch * (4 + self.max_context), dtype=torch.long, pin_memory=True)
            entry.input_array = entry.input_host.numpy()
            entry.input_device = torch.zeros_like(entry.input_host, device='cuda')
            entry.token_ids = entry.input_device[:batch]
            entry.positions = entry.input_device[batch:2 * batch]
            entry.write_slots = entry.input_device[2 * batch:3 * batch]
            entry.context_lengths = entry.input_device[3 * batch:4 * batch]
            entry.context_lengths.fill_(1)
            entry.context_slots = entry.input_device[4 * batch:].view(batch, self.max_context)
            entry.input_ready = torch.cuda.Event()
        if self.attention_backend == "flashinfer" and decode_bucket and not self.native_decode:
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
        for provider in self.resource_providers:
            pointers.update(provider())
        return pointers

    def _fill(self, entry: GraphEntry, plan: StepPlan, *, track_copy: bool = True) -> None:
        if entry.input_host is not None:
            # Diagnostics can enqueue several steps without a sampling sync.
            # Wait only for the previous H2D before mutating its pinned source.
            if entry.input_in_flight:
                entry.input_ready.synchronize()
            count = pack_step_inputs(entry.input_array, entry.batch, self.max_context, plan,
                                     dense_context=entry.decode_attention is None)
            entry.input_device[:count].copy_(entry.input_host[:count], non_blocking=True)
            if track_copy:
                entry.input_ready.record()
            entry.input_in_flight = track_copy
            self._fill_attention(entry, plan)
            return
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
        self._fill_attention(entry, plan)

    def _fill_attention(self, entry, plan):
        if entry.decode_attention is not None:
            indptr = [0]
            indices = []
            last_page_len = []
            block_size = self.cache.geometry.block_size
            for task in plan.tasks:
                indices.extend(slot // block_size for slot in task.context_slots[::block_size])
                indptr.append(len(indices))
                last_page_len.append((task.context_length - 1) % block_size + 1)
            for _ in range(entry.batch - len(plan.tasks)):
                indices.append(0)
                indptr.append(len(indices))
                last_page_len.append(1)
            self._plan_attention(entry, indptr, indices, last_page_len)



class PrefillExecutionPlan:
    """Eager chunks use the same model and physical KV as persistent decode.

    Create only after graph storage is frozen: its workspace is not part of the
    decode archive. A recovered history chunk never samples committed tokens.
    """
    def __init__(self, model, cache, stream, config, rank):
        self.model, self.cache, self.stream = model, cache, stream
        self.config, self.rank = config, rank
        self.attention = None
        if config.prefill_chunk_size and config.attention == "flashinfer":
            from .prefill_attention import PagedChunkAttention
            self.attention = PagedChunkAttention()

    def __call__(self, chunk, blocks, *, logits_required=False):
        config, model = self.config, self.model
        with torch.cuda.stream(self.stream), torch.inference_mode():
            if self.attention is not None:
                self.attention.plan(past_slots=chunk.past_slots, write_slots=chunk.write_slots,
                    blocks=blocks, page_size=config.block_size,
                    num_qo_heads=model.config.num_attention_heads,
                    num_kv_heads=model.config.num_key_value_heads,
                    head_dim=model.config.head_dim, dtype=self.cache.key.dtype)
            return model.prefill_chunk(
                torch.tensor(chunk.token_ids, device="cuda", dtype=torch.long),
                torch.tensor(chunk.write_slots, device="cuda", dtype=torch.long),
                torch.tensor(chunk.past_slots, device="cuda", dtype=torch.long), self.cache,
                sample=chunk.sample and (config.decode_fastpath or self.rank == 0 or logits_required),
                prefill_attention=self.attention)


    def batch(self, chunks, block_tables, *, logits_required=False):
        config, model = self.config, self.model
        with torch.cuda.stream(self.stream), torch.inference_mode():
            if self.attention is not None:
                self.attention.plan_batch(chunks, block_tables, page_size=config.block_size,
                    num_qo_heads=model.config.num_attention_heads,
                    num_kv_heads=model.config.num_key_value_heads,
                    head_dim=model.config.head_dim, dtype=self.cache.key.dtype)
                attention = self.attention
            else:
                from .prefill_attention import TorchBatchPrefill
                attention = TorchBatchPrefill(chunks, self.cache.key.device)
            tokens, positions, slots, rows = [], [], [], []
            for chunk in chunks:
                tokens.extend(chunk.token_ids)
                positions.extend(range(chunk.start, chunk.start + len(chunk.token_ids)))
                slots.extend(chunk.write_slots)
                if chunk.sample and (config.decode_fastpath or self.rank == 0 or logits_required):
                    rows.append(len(tokens) - 1)
            tensors = [torch.tensor(values, device=self.cache.key.device, dtype=torch.long)
                       for values in (tokens, positions, slots, rows)]
            return model.prefill_batch(*tensors[:3], self.cache, attention, tensors[3])
