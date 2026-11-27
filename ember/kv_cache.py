"""Paged KV ownership and GPU storage.

The scheduler owns logical block assignments. The model only sees stable
physical slot numbers; request turnover never changes the cache tensor address.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheGeometry:
    layers: int
    blocks: int
    block_size: int
    kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        if min(self.layers, self.blocks, self.block_size, self.kv_heads, self.head_dim) <= 0:
            raise ValueError("all KV cache dimensions must be positive")
        if self.blocks < 2:
            raise ValueError("block 0 is reserved for padded graph rows")

    @property
    def total_slots(self) -> int:
        return self.blocks * self.block_size


class BlockAllocator:
    """Reserves block 0 as a safe target for inactive CUDA-graph rows."""

    def __init__(self, blocks: int):
        if blocks < 2:
            raise ValueError("at least two blocks are required")
        self._free = deque(range(1, blocks))
        self._owned: dict[str, tuple[int, ...]] = {}

    @property
    def free_count(self) -> int:
        return len(self._free)

    def reserve(self, request_id: str, count: int) -> tuple[int, ...] | None:
        if count < 1:
            raise ValueError("a request must reserve at least one block")
        if request_id in self._owned:
            raise ValueError(f"duplicate request id: {request_id}")
        if count > len(self._free):
            return None
        blocks = tuple(self._free.popleft() for _ in range(count))
        self._owned[request_id] = blocks
        return blocks

    def release(self, request_id: str) -> None:
        blocks = self._owned.pop(request_id)
        self._free.extend(blocks)

    def blocks_for(self, request_id: str) -> tuple[int, ...]:
        return self._owned[request_id]


class PagedKVStore:
    """Persistent GPU buffers used by both eager and captured forwards."""

    def __init__(self, geometry: CacheGeometry, *, device: str, dtype: object):
        import torch

        self.geometry = geometry
        shape = (geometry.layers, geometry.total_slots, geometry.kv_heads, geometry.head_dim)
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros(shape, device=device, dtype=dtype)

    def write(self, layer: int, slots: object, key: object, value: object) -> None:
        self.key[layer].index_copy_(0, slots, key)
        self.value[layer].index_copy_(0, slots, value)

    def read(self, layer: int, slots: object) -> tuple[object, object]:
        # slots: [batch, fixed_context]. The fixed shape keeps graph topology stable.
        batch, context = slots.shape
        flat = slots.reshape(-1)
        shape = (batch, context, self.geometry.kv_heads, self.geometry.head_dim)
        return (
            self.key[layer].index_select(0, flat).reshape(shape),
            self.value[layer].index_select(0, flat).reshape(shape),
        )

    def paged(self, layer: int) -> tuple[object, object]:
        shape = (self.geometry.blocks, self.geometry.block_size,
                 self.geometry.kv_heads, self.geometry.head_dim)
        return self.key[layer].view(shape), self.value[layer].view(shape)
