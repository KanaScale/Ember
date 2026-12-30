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
        self.capacity = blocks - 1
        self._free = deque(range(1, blocks))
        self._owned: dict[str, tuple[int, ...]] = {}
        self.references = [0] * blocks
        self.residency = None
        self.physical_capacity = None

    def configure_residency(self, tracker, max_groups=None):
        if self._owned:
            raise ValueError('physical page policy must bind before request admission')
        from .kv_page_pool import PackedFreePages
        self.residency = tracker
        self._free = PackedFreePages(self.capacity + 1, tracker.blocks_per_group,max_groups)
        tracker.group_limit = self._free.max_groups
        self.physical_capacity = self._free.capacity if max_groups is not None else None

    def resize_residency(self, groups):
        pool = self._free
        if self._owned or groups<pool.live_groups or groups>len(pool.full):
            raise ValueError('resize requires idle KV pages within the reserved range')
        pool.max_groups = self.residency.group_limit = groups
        pool.capacity = self.physical_capacity = min(self.capacity,groups*pool.group_size-1)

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
        for block in blocks:
            self.retain(block)
        return blocks

    def grow(self, request_id: str, count: int) -> tuple[int, ...] | None:
        """Append pages atomically; existing slots and tensor addresses stay put."""
        owned = self._owned[request_id]
        extra = max(0, count - len(owned))
        if extra > self.free_count:
            return None
        added = tuple(self._free.popleft() for _ in range(extra))
        for block in added:
            self.retain(block)
        owned += added
        self._owned[request_id] = owned
        return owned

    def release(self, request_id: str) -> None:
        blocks = self._owned.pop(request_id)
        for block in blocks:
            self.drop(block)

    def retain(self, block):
        if self.residency is not None and self.references[block] == 0:
            self.residency.retain(block)
        self.references[block] += 1

    def drop(self, block):
        self.references[block] -= 1
        if self.references[block] == 0:
            if self.residency is not None:
                self.residency.drop(block)
            self._free.append(block)

    def attach(self, request_id, blocks):
        self._owned[request_id] = blocks
        for block in blocks:
            self.retain(block)

    def replace(self, request_id, blocks):
        previous = self._owned[request_id]
        # Retain the published pages before dropping the old request ownership.
        self.attach(request_id, blocks)
        for block in previous:
            self.drop(block)

    def copy_on_write(self, request_id, page):
        blocks = list(self._owned[request_id])
        source = blocks[page]
        destination = self._free.popleft()
        self.retain(destination)
        # Source's request reference becomes a copy pin, dropped after GPU copy.
        blocks[page] = destination
        self._owned[request_id] = tuple(blocks)
        return source, destination

    def blocks_for(self, request_id: str) -> tuple[int, ...]:
        return self._owned[request_id]


class PagedKVStore:
    """Persistent GPU buffers used by both eager and captured forwards."""

    groups = windows = ()

    def __init__(self, geometry: CacheGeometry, *, device: str, dtype: object,
                 elastic=False, foundry=False, kv_dtype=None):
        import torch

        self.geometry = geometry
        self.compute_dtype = dtype
        dtype = kv_dtype or dtype
        self.virtual = None
        if elastic:
            from .kv_vmm import KVVirtualMemory
            self.virtual = KVVirtualMemory(geometry, dtype)
            self.key, self.value = self.virtual.key, self.virtual.value
            if foundry:
                from foundry import ops
                ops.note_reserved_allocation(self.virtual.base, self.virtual.plan.virtual_bytes)
            return
        shape = (geometry.layers, geometry.total_slots, geometry.kv_heads, geometry.head_dim)
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros(shape, device=device, dtype=dtype)

    def zero(self):
        if self.virtual is not None:
            self.virtual.zero()
        else:
            self.key.zero_()
            self.value.zero_()

    def diagnostic_blocks(self, blocks):
        from contextlib import nullcontext
        return self.virtual.diagnostic_blocks(blocks) if self.virtual is not None else nullcontext()

    def register_resources(self, resources):
        if self.virtual is not None:
            self.virtual.register_resources(resources)

    def close(self):
        if self.virtual is not None:
            self.virtual.close()
            self.key = self.value = None

    def write(self, layer: int, slots: object, key: object, value: object) -> None:
        if self.key.dtype != self.compute_dtype:
            import torch
            for tensor, data in ((self.key,key), (self.value,value)):
                src = data.clamp(-448,448).to(tensor.dtype)
                tensor[layer].view(torch.uint8).index_copy_(0,slots,src.view(torch.uint8))
            return
        self.key[layer].index_copy_(0, slots, key)
        self.value[layer].index_copy_(0, slots, value)

    def copy_pages(self, copies):
        page_size = self.geometry.block_size
        if self.virtual is not None:
            # Dense VMM stores both planes contiguously. Copy only the live prefix.
            rows = self.virtual.token_rows
            for copy in copies:
                src, dst = copy.source * page_size, copy.destination * page_size
                rows[dst:dst + copy.tokens].copy_(rows[src:src + copy.tokens])
            return
        for copy in copies:
            source, destination = copy.source * page_size, copy.destination * page_size
            for tensor in (self.key, self.value):
                tensor[:, destination:destination + copy.tokens].copy_(tensor[:, source:source + copy.tokens])

    def read(self, layer: int, slots: object) -> tuple[object, object]:
        # slots: [batch, fixed_context]. The fixed shape keeps graph topology stable.
        batch, context = slots.shape
        flat = slots.reshape(-1)
        shape = (batch, context, self.geometry.kv_heads, self.geometry.head_dim)
        if self.key.dtype != self.compute_dtype:
            import torch
            return tuple(t[layer].view(torch.uint8).index_select(0,flat).view(t.dtype)
                         .reshape(shape).to(self.compute_dtype) for t in (self.key,self.value))
        return (
            self.key[layer].index_select(0, flat).reshape(shape),
            self.value[layer].index_select(0, flat).reshape(shape),
        )

    def paged(self, layer: int) -> tuple[object, object]:
        shape = (self.geometry.blocks, self.geometry.block_size,
                 self.geometry.kv_heads, self.geometry.head_dim)
        return self.key[layer].view(shape), self.value[layer].view(shape)


def kv_resource_specs(geometry, dtype):
    """Address-free declarations used for pre-allocation capacity planning."""
    from ember.resources.resource_manifest import StorageSpec, _WIDTH
    from ember.resources.resource_schema import ResourceSpec
    size = (geometry.layers * geometry.total_slots * geometry.kv_heads
            * geometry.head_dim * _WIDTH[dtype])
    return tuple(ResourceSpec(f'kv:{name}', 'kv-cache',
        StorageSpec(f'kv:{name}', size, dtype, initialization='zero'), restore_content='zero')
        for name in ('key', 'value'))
