"""CUDA driver VMM provider; fixed external VA, independently owned backing.

Only map/unmap boundaries invoke the driver. Tensor views and captured model
kernels are unchanged. All calls use the worker's current device and stream.
"""
from contextlib import contextmanager
from .kv_residency import KVResidencyPlan

KV_BASE_ADDRESS = 0x600000000000


def checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f'CUDA VMM: {status}')
    return values[0] if len(values) == 1 else values


class _CudaArray:
    def __init__(self, pointer, size, owner):
        self.owner = owner
        self.__cuda_array_interface__ = {'shape': (size,), 'strides': None,
            'typestr': '|u1', 'data': (pointer, False), 'version': 3}


class KVVirtualMemory:
    def __init__(self, geometry, dtype, *, split=None, windows=None, saved_windows=None):
        import torch
        from cuda.bindings import driver as cuda
        self.cuda = cuda
        self.device = torch.cuda.current_device()
        self.prop = cuda.CUmemAllocationProp()
        self.prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = self.device
        granularity = checked(cuda.cuMemGetAllocationGranularity(self.prop,
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        width = torch.empty((), dtype=dtype).element_size()
        page_bytes = geometry.block_size * geometry.kv_heads * geometry.head_dim * width
        if windows:
            from .window_plan import WindowPlan
            self.plan = (WindowPlan.build(geometry,windows,width,granularity) if saved_windows is None
                         else WindowPlan.restore(saved_windows,geometry,windows,width,granularity))
        elif split:
            from .split_kv import SplitKVPlan
            self.plan = SplitKVPlan.build(geometry,split,width,granularity)
        else:
            self.plan = KVResidencyPlan(geometry.layers, geometry.blocks, page_bytes, granularity)
        self.base = int(checked(cuda.cuMemAddressReserve(self.plan.virtual_bytes,
            granularity, KV_BASE_ADDRESS, 0)))
        if self.base != KV_BASE_ADDRESS:
            checked(cuda.cuMemAddressFree(self.base, self.plan.virtual_bytes))
            raise RuntimeError('fixed KV virtual address unavailable')
        self.access = cuda.CUmemAccessDesc()
        self.access.location = self.prop.location
        self.access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.mapped = set()
        self.commits = self.releases = self.peak_bytes = 0
        self.update({'commit': [0], 'release': []})
        # The array interface wraps the reservation without allocating or touching it.
        raw = torch.as_tensor(_CudaArray(self.base, self.plan.virtual_bytes, self), device='cuda')
        if windows:
            self.bands = self.plan.views(raw.view(dtype),geometry)
            self.key,self.value = self.bands[0]
            return
        if split:
            self.key,self.value = self.plan.views(raw.view(dtype))
            return
        self._bind_dense(raw.view(dtype), geometry)

    def _bind_dense(self, typed, geometry):
        plane_elements = geometry.kv_heads * geometry.head_dim
        shape = (geometry.layers, geometry.total_slots, geometry.kv_heads, geometry.head_dim)
        strides = (plane_elements, 2 * geometry.layers * plane_elements, geometry.head_dim, 1)
        # Each token stores all K planes followed by all V planes. Exclude VMM padding.
        self.token_rows = typed[:geometry.total_slots * strides[1]].view(geometry.total_slots, strides[1])
        self.key = typed.as_strided(shape, strides)
        self.value = typed.as_strided(shape, strides, geometry.layers * plane_elements)

    def _map_private(self,address,size):
        cuda = self.cuda
        handle = checked(cuda.cuMemCreate(size,self.prop,0))
        try:
            checked(cuda.cuMemMap(address,size,0,handle,0))
        finally:
            checked(cuda.cuMemRelease(handle))
        checked(cuda.cuMemSetAccess(address,size,[self.access],1))

    def addresses(self, group):
        return tuple(self.base+offset for offset,_ in self.plan.ranges(group))

    def update(self, delta):
        cuda = self.cuda
        # The worker drains any submitted command before entering this boundary.
        # Copy pins and prefix references are included by the coordinator tracker.
        for group in delta['release']:
            for offset,size in self.plan.ranges(group):
                checked(cuda.cuMemUnmap(self.base+offset,size))
            self.mapped.remove(group)
            self.releases += 1
        for group in delta['commit']:
            for offset,size in self.plan.ranges(group):
                address = self.base+offset
                self._map_private(address,size)
            self.mapped.add(group)
            # Model writes and COW initialize every valid token before attention
            # reads it. Only the graph's padding group needs initial contents.
            if group == 0:
                self.zero((group,))
            self.commits += 1
        self.peak_bytes = max(self.peak_bytes, len(self.mapped) * self.plan.group_bytes)

    def zero(self, groups=None):
        import torch
        stream = torch.cuda.current_stream().cuda_stream
        for group in self.mapped if groups is None else groups:
            for offset,size in self.plan.ranges(group):
                checked(self.cuda.cuMemsetD8Async(self.base+offset,0,size,stream))

    @contextmanager
    def diagnostic_blocks(self, blocks):
        import torch
        added = sorted({b // self.plan.blocks_per_group for b in blocks} - self.mapped)
        self.update({'commit': added, 'release': []})
        try:
            yield
        finally:
            torch.cuda.current_stream().synchronize()
            self.update({'commit': [], 'release': added})

    def report(self):
        return {'virtual_bytes': self.plan.virtual_bytes,
                'resident_bytes': len(self.mapped) * self.plan.group_bytes,
                'peak_resident_bytes': self.peak_bytes, 'mapped_groups': sorted(self.mapped),
                'commits': self.commits, 'releases': self.releases}

    def register_resources(self, resources):
        resources.contract('kv_residency', self.plan.description())
        resources.handle('kv:vmm-owner', self, owner='kv-cache', pointers={'kv:virtual_base': self.base})
        # Static tensor extents describe VA, not the amount of physical backing.
        resources.residency(self.key, self.report)

    def close(self):
        self.update({'commit': [], 'release': sorted(self.mapped)})
        checked(self.cuda.cuMemAddressFree(self.base, self.plan.virtual_bytes))
        self.key = self.value = self.token_rows = None
