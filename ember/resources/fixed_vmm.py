"""Fixed CUDA virtual ranges that outlive their physical backing."""
from ember.cache.kv_vmm import checked


class FixedVMM:
    def __init__(self):
        import torch
        from cuda.bindings import driver as cuda
        self.cuda = cuda
        self.prop = cuda.CUmemAllocationProp()
        self.prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = torch.cuda.current_device()
        self.access = cuda.CUmemAccessDesc()
        self.access.location = self.prop.location
        self.access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.base = self.size = self.generation = 0
        self.mapped = False

    def reserve(self, address, nbytes):
        c = self.cuda
        granule = checked(c.cuMemGetAllocationGranularity(self.prop,
                           c.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        self.granule = granule
        self.size = (nbytes + granule - 1) // granule * granule
        self.base = int(checked(c.cuMemAddressReserve(self.size, granule, address, 0)))
        if self.base != address:
            self.release(None)
            raise ValueError('requested execution image address unavailable')

    def view(self, offset, nbytes, dtype):
        # An unmapped VA has no CUDA pointer attributes. Supply its device
        # explicitly and borrow the reservation with no allocator or deleter.
        import torch
        address = self.base + offset
        device = torch.device('cuda', self.prop.location.id)
        storage = torch._C._construct_storage_from_data_pointer(address, device, nbytes)
        tensor = torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (nbytes,), (1,))
        if tensor.data_ptr() != address:
            raise ValueError('tensor does not alias its VMM range')
        return tensor.view(dtype)

    def commit(self, offset=0, nbytes=None):
        if not self.base or self.mapped:
            raise RuntimeError('VMM range is not parked')
        c = self.cuda
        if nbytes is None:
            begin, end = 0, self.size
        else:
            if offset < 0 or nbytes <= 0 or offset + nbytes > self.size:
                raise ValueError('invalid VMM window')
            begin = offset // self.granule * self.granule
            end = (offset+nbytes+self.granule-1) // self.granule * self.granule
        self.live_base, self.live_size = self.base + begin, end - begin
        handle = checked(c.cuMemCreate(self.live_size, self.prop, 0))
        try:
            checked(c.cuMemMap(self.live_base, self.live_size, 0, handle, 0))
            self.mapped = True
        finally:
            checked(c.cuMemRelease(handle))
        checked(c.cuMemSetAccess(self.live_base, self.live_size, [self.access], 1))
        self.generation += 1

    def park(self):
        if not self.mapped:
            raise RuntimeError('VMM range is not active')
        checked(self.cuda.cuMemUnmap(self.live_base, self.live_size))
        self.mapped = False

    def release(self, allocation):
        if self.mapped:
            self.park()
        if self.base:
            checked(self.cuda.cuMemAddressFree(self.base, self.size))
            self.base = 0

    def report(self):
        return dict(address=self.base, virtual_bytes=self.size, generation=self.generation,
                    resident_bytes=self.live_size if self.mapped else 0)
