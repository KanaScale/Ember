"""Plan attention over Ember's paged KV storage."""

from __future__ import annotations

import time
from itertools import pairwise
from math import ceil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

def chunk_page_metadata(
    past_slots: tuple[int, ...], write_slots: tuple[int, ...],
    blocks: tuple[int, ...], page_size: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, ...], tuple[int, ...]]:
    """Map a logical prompt prefix to the physical pages owned by one request."""
    if not write_slots or page_size < 1:
        raise ValueError("a chunk and a positive page size are required")
    total = len(past_slots) + len(write_slots)
    pages = ceil(total / page_size)
    if pages > len(blocks):
        raise ValueError("chunk exceeds reserved KV pages")
    for position, slot in enumerate((*past_slots, *write_slots)):
        expected = blocks[position // page_size] * page_size + position % page_size
        if slot != expected:
            raise ValueError("chunk slots do not match the request page table")
    return (0, len(write_slots)), (0, pages), blocks[:pages], ((total - 1) % page_size + 1,)


def _mixed_wrapper(base):
    # The qualified FlashInfer planner selects the backend per plan. Keep
    # its eligibility checks and the original per-slot workspace bindings.
    class MixedWrapper(base):
        prefer_fa2 = False
        fa2_overrides = 0

        def _determine_auto_backend(self, *args, **kwargs):
            backend = super()._determine_auto_backend(*args, **kwargs)
            if backend == 'fa3' and self.prefer_fa2:
                self.fa2_overrides += 1
                return 'fa2'
            return backend

    return MixedWrapper


class PagedChunkAttention:
    """Plan once per chunk and reuse the plan across all Qwen3 layers."""

    request_capacity = 0
    mixed_fa2_policy = 'auto'
    split_rows = 0

    def __init__(self, *, workspace_bytes: int = 128 * 1024 * 1024, workspace=None, step_resources=None,
                 graph_options=None, request_capacity=0, mixed_fa2_policy='auto', groups=(), fa3_config=None,
                 graph_shape=None):
        import torch

        self.torch = torch
        self.step_resources = step_resources
        self.request_capacity = request_capacity
        if workspace is None:
            workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
        elif (workspace.dtype != torch.uint8 or not workspace.is_cuda
              or not workspace.is_contiguous() or workspace.numel() < workspace_bytes):
            raise ValueError('invalid externally bound prefill workspace')
        self.fa3_config = fa3_config
        if graph_options is None and fa3_config is None:
            self.mixed_fa2_policy = mixed_fa2_policy
        if fa3_config is not None:
            from .vllm_ops import PagedFA3
            rows, batch = graph_shape or (None, fa3_config.max_batch)
            self.wrapper = PagedFA3(fa3_config, batch, graph_rows=rows)
        else:
            from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
            wrapper = BatchPrefillWithPagedKVCacheWrapper
            if self.mixed_fa2_policy in ('rows', 'tokens'):
                wrapper = _mixed_wrapper(wrapper)
            def make_plan(**options):
                def planner():
                    return wrapper(workspace, kv_layout="NHD", **options)
                if not groups:
                    return planner()
                from ember.cache.layer_attention import LayerAttention
                return LayerAttention(planner, groups)
            self.wrapper = make_plan(**(graph_options or {}))
            if self.mixed_fa2_policy == 'split':
                # Keep the restored initializer's allocation order unchanged.
                self.make_plan = make_plan
        self.workspace = workspace
        self.plan_calls = 0
        self.plan_seconds = 0.0
        self.metadata_seconds = 0.0
        self.tensor_seconds = 0.0
        self.wrapper_plan_seconds = 0.0

    def plan(
        self, *, past_slots: tuple[int, ...], write_slots: tuple[int, ...],
        blocks: tuple[int, ...], page_size: int, num_qo_heads: int,
        num_kv_heads: int, head_dim: int, dtype: torch.dtype,
    ) -> None:
        started = time.perf_counter()
        self.split_rows = 0
        if self.mixed_fa2_policy in ('rows', 'tokens'):
            self.wrapper.prefer_fa2 = False
        qo, kv, indices, last = chunk_page_metadata(
            past_slots, write_slots, blocks, page_size,
        )
        self._plan_metadata((qo, kv, indices, last), page_size, num_qo_heads,
                            num_kv_heads, head_dim, dtype, started)

    def plan_batch(self, chunks, block_tables, *, page_size, num_qo_heads,
                   num_kv_heads, head_dim, dtype, mixed_rows=0, retain_metadata=False):
        started = time.perf_counter()
        if self.mixed_fa2_policy == 'split':
            # mixed_chunks puts exactly one row per decode task first. A
            # one-token prompt suffix still belongs to the prefill plan.
            self.split_rows = mixed_rows
            if mixed_rows:
                dec = batch_page_metadata(chunks[:mixed_rows], block_tables[:mixed_rows], page_size)
                self._plan_metadata(dec, page_size, num_qo_heads, num_kv_heads, head_dim, dtype, started,
                                    wrapper=self.decode_wrapper)
                started = time.perf_counter()
                chunks, block_tables = chunks[mixed_rows:], block_tables[mixed_rows:]
        metadata = batch_page_metadata(chunks, block_tables, page_size, self.request_capacity)
        if self.mixed_fa2_policy in ('rows', 'tokens'):
            # Query offsets include the live prefill volume. Trailing padding adds no tokens.
            qo = metadata[0]
            total = qo[-1] if self.mixed_fa2_policy == 'tokens' else len(chunks)
            self.wrapper.prefer_fa2 = bool(mixed_rows) and 2 * sum(b - a == 1 for a, b in pairwise(qo)) > total
        self._plan_metadata(metadata, page_size, num_qo_heads, num_kv_heads, head_dim, dtype, started,
                            retain_metadata=retain_metadata)

    def _plan_metadata(self, metadata, page_size, num_qo_heads, num_kv_heads, head_dim, dtype, started,
                       *, retain_metadata=False, wrapper=None):
        torch = self.torch
        qo, kv, indices, last = metadata
        metadata_done = time.perf_counter()
        if self.step_resources is not None:
            qo_tensor,kv_tensor,indices_tensor,last_tensor = self.step_resources.attention_metadata(
                qo=qo,kv=kv,indices=indices,last=last)
        else:
            qo_tensor = torch.tensor(qo, dtype=torch.int32)
            kv_tensor = torch.tensor(kv, dtype=torch.int32)
            indices_tensor = torch.tensor(indices, dtype=torch.int32)
            last_tensor = torch.tensor(last, dtype=torch.int32)
        tensors_done = time.perf_counter()
        planner = self.wrapper if wrapper is None else wrapper
        planner.plan(
            qo_tensor,
            kv_tensor,
            indices_tensor,
            last_tensor,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            page_size=page_size,
            causal=True,
            q_data_type=torch.bfloat16 if dtype==torch.float8_e4m3fn else dtype,
            kv_data_type=dtype,
            non_blocking=retain_metadata,
        )
        finished = time.perf_counter()
        self.plan_calls += 1
        self.plan_seconds += finished - started
        self.metadata_seconds += metadata_done - started
        self.tensor_seconds += tensors_done - metadata_done
        self.wrapper_plan_seconds += finished - tensors_done

    def run(self, query: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor], *, out=None) -> torch.Tensor:
        if (n := self.split_rows):
            if out is None:
                out = self.torch.empty_like(query)
            self.decode_wrapper.run(query[:n], cache, out=out[:n])
            self.wrapper.run(query[n:], cache, out=out[n:])
            return out
        if out is None:
            return self.wrapper.run(query, cache)
        return self.wrapper.run(query, cache, out=out)


def batch_page_metadata(chunks, block_tables, page_size, request_capacity=0):
    qo, kv, indices, last = [0], [0], [], []
    for chunk, blocks in zip(chunks, block_tables):
        length = chunk.start + len(chunk.token_ids)
        pages = (length + page_size - 1) // page_size
        qo.append(qo[-1] + len(chunk.token_ids))
        kv.append(kv[-1] + pages)
        indices.extend(blocks[:pages])
        last.append((length - 1) % page_size + 1)
    if request_capacity:
        # FA3 schedules zero query tiles for these trailing descriptors.
        # One reserved page gives each descriptor a valid, nonnegative KV length.
        missing = request_capacity-len(chunks)
        qo.extend([qo[-1]]*missing)
        kv.extend(range(kv[-1]+1,kv[-1]+missing+1))
        indices.extend([0]*missing)
        last.extend([1]*missing)
    return tuple(qo), tuple(kv), tuple(indices), tuple(last)


class TorchBatchPrefill:
    """Portable reference: batched projections/MLP, per-sequence SDPA."""
    def __init__(self, chunks, device):
        import torch
        self.spans = []
        start = 0
        for chunk in chunks:
            end = start + len(chunk.token_ids)
            slots = torch.tensor(chunk.past_slots + chunk.write_slots, device=device, dtype=torch.long)
            mask = torch.arange(len(slots), device=device)[None, :] <= torch.arange(
                chunk.start, chunk.start + len(chunk.token_ids), device=device)[:, None]
            self.spans.append((start, end, slots, mask))
            start = end

    def run(self, query, cache):
        import torch
        from torch.nn.functional import scaled_dot_product_attention
        key, value = (tensor.flatten(0, 1) for tensor in cache)
        outputs = []
        for start, end, slots, mask in self.spans:
            if getattr(cache,'window',0):
                distance = torch.arange(len(slots)-(end-start),len(slots),device=query.device)[:,None]
                mask = mask & (distance-torch.arange(len(slots),device=query.device)[None,:]<cache.window)
            q = query[start:end].transpose(0, 1).unsqueeze(0)
            k, v = (tensor.index_select(0, slots).transpose(0, 1).unsqueeze(0) for tensor in (key, value))
            outputs.append(scaled_dot_product_attention(q, k, v, attn_mask=mask,
                           enable_gqa=True).squeeze(0).transpose(0, 1))
        return torch.cat(outputs)
