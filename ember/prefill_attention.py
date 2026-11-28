"""Optional FlashInfer attention over Ember's existing paged KV storage."""

from __future__ import annotations

import time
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


class PagedChunkAttention:
    """Plan once per chunk and reuse the plan across all Qwen3 layers."""

    def __init__(self, *, workspace_bytes: int = 128 * 1024 * 1024):
        import torch
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        self.torch = torch
        workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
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
        torch = self.torch
        started = time.perf_counter()
        qo, kv, indices, last = chunk_page_metadata(
            past_slots, write_slots, blocks, page_size,
        )
        metadata_done = time.perf_counter()
        qo_tensor = torch.tensor(qo, dtype=torch.int32)
        kv_tensor = torch.tensor(kv, dtype=torch.int32)
        indices_tensor = torch.tensor(indices, dtype=torch.int32)
        last_tensor = torch.tensor(last, dtype=torch.int32)
        tensors_done = time.perf_counter()
        self.wrapper.plan(
            qo_tensor,
            kv_tensor,
            indices_tensor,
            last_tensor,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            page_size=page_size,
            causal=True,
            q_data_type=dtype,
            kv_data_type=dtype,
            non_blocking=False,
        )
        finished = time.perf_counter()
        self.plan_calls += 1
        self.plan_seconds += finished - started
        self.metadata_seconds += metadata_done - started
        self.tensor_seconds += tensors_done - metadata_done
        self.wrapper_plan_seconds += finished - tensors_done

    def run(self, query: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.wrapper.run(query, cache)
