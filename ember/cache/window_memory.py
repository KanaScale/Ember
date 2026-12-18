"""Per-window CUDA mappings under one graph-stable virtual reservation."""
from contextlib import contextmanager

from .kv_vmm import KVVirtualMemory, checked
from .layer_attention import WindowedKVStore, LayerPages


class LayerViews(tuple):
    """Kernel arguments are prebound by layer, even for interleaved groups."""
    @property
    def dtype(self):
        return self[0].dtype

    @property
    def device(self):
        return self[0].device

    def stride(self,axis):
        if axis!=1 or any(t.stride(0)!=self[0].stride(0) for t in self[1:]):
            raise ValueError('one saved kernel stride cannot represent different window widths')
        return self[0].stride(0)

    def view(self,dtype):
        # The activation arena only needs a device and dtype anchor.
        return self[0].view(dtype)


class WindowMemory(KVVirtualMemory):
    def __init__(self,geometry,dtype,windows,saved=None):
        self.cold = set()
        self.zero_handles = {}
        self.retired = self.restored = 0
        super().__init__(geometry,dtype,windows=windows,saved_windows=saved)

    def _region(self,i,group):
        offset,size = self.plan.ranges(group)[i]
        return self.base+offset,size

    def _retire(self,i,group):
        # Kernels may speculatively read masked history. Keep a shared,
        # zero-filled read-only mapping, never an unmapped address.
        import torch
        cuda = self.cuda
        address,size = self._region(i,group)
        checked(cuda.cuMemUnmap(address,size))
        first = i not in self.zero_handles
        if first:
            self.zero_handles[i] = checked(cuda.cuMemCreate(size,self.prop,0))
        checked(cuda.cuMemMap(address,size,0,self.zero_handles[i],0))
        if first:
            checked(cuda.cuMemSetAccess(address,size,[self.access],1))
            stream = torch.cuda.current_stream()
            checked(cuda.cuMemsetD8Async(address,0,size,stream.cuda_stream))
            stream.synchronize()
        readonly = cuda.CUmemAccessDesc()
        readonly.location = self.prop.location
        readonly.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
        checked(cuda.cuMemSetAccess(address,size,[readonly],1))
        self.cold.add((i,group))
        self.retired += 1

    def _restore(self,i,group):
        cuda = self.cuda
        address,size = self._region(i,group)
        checked(cuda.cuMemUnmap(address,size))
        self.cold.remove((i,group))
        self._release_unused()
        self._map_private(address,size)
        self.restored += 1

    def _release_unused(self):
        active = {i for i,_ in self.cold}
        for i in self.zero_handles.keys()-active:
            checked(self.cuda.cuMemRelease(self.zero_handles.pop(i)))

    def _resident(self):
        sizes = self.plan.ranges(0)
        return (len(self.mapped)*self.plan.group_bytes
                -sum(sizes[i][1] for i,_ in self.cold)
                +sum(sizes[i][1] for i in self.zero_handles))

    def update(self,delta):
        peak = self.peak_bytes
        for group in delta['release']:
            for i in range(len(self.plan.spans)):
                self.cold.discard((i,group))
        if delta['release']:
            self._release_unused()
        super().update(delta)
        peak = max(peak,self._resident())
        for key in delta.get('retire_windows',()):
            self._retire(*key)
        for key in delta.get('restore_windows',()):
            self._restore(*key)
        self.peak_bytes = max(peak,self._resident())

    def zero(self,groups=None):
        import torch
        stream = torch.cuda.current_stream().cuda_stream
        for group in self.mapped if groups is None else groups:
            for i,(offset,size) in enumerate(self.plan.ranges(group)):
                if (i,group) not in self.cold:
                    checked(self.cuda.cuMemsetD8Async(self.base+offset,0,size,stream))

    @contextmanager
    def diagnostic_blocks(self,blocks):
        blocks = tuple(blocks)
        groups = {b//self.plan.blocks_per_group for b in blocks}
        restore = [key for key in self.cold if key[1] in groups]
        with super().diagnostic_blocks(blocks):
            self.update(dict(commit=[],release=[],restore_windows=restore))
            try:
                yield
            finally:
                if restore:
                    import torch
                    torch.cuda.current_stream().synchronize()
                    self.update(dict(commit=[],release=[],retire_windows=restore))

    def report(self):
        data = super().report()
        data.update(resident_bytes=self._resident(),window_releases=self.retired,
                    window_restores=self.restored,shared_zero_regions=len(self.zero_handles),
                    group_resident_bytes=[(len(self.mapped)-sum(j==i for j,_ in self.cold)
                                           +int(i in self.zero_handles))*size
                                          for i,(_,size) in enumerate(self.plan.ranges(0))])
        return data


class ReclaimingKVStore(WindowedKVStore):
    def __init__(self,geometry,*,windows,device,dtype,kv_dtype=None,elastic=True,foundry=False,saved=None):
        self.geometry,self.compute_dtype,self.windows = geometry,dtype,windows
        self.virtual = memory = WindowMemory(geometry,kv_dtype or dtype,windows,saved)
        if foundry:
            from foundry import ops
            ops.note_reserved_allocation(memory.base,memory.plan.virtual_bytes)
        self.groups = memory.plan.spans
        self.bands = memory.bands
        self.key,self.value = layer_views(geometry,windows,self.groups,self.bands)
        self._pages = []
        for layer,span in enumerate(windows):
            shape = (geometry.blocks,geometry.block_size,geometry.kv_heads,geometry.head_dim)
            pages = LayerPages(t[layer].view(shape) for t in (self.key,self.value))
            pages.group,pages.window = self.groups.index(span),span
            self._pages.append(pages)

    def copy_pages(self,copies):
        for copy in copies:
            src = copy.source*self.geometry.block_size
            dst = copy.destination*self.geometry.block_size
            for pair in self.bands:
                for t in pair:
                    t[:,dst:dst+copy.tokens].copy_(t[:,src:src+copy.tokens])

    def register_resources(self,resources):
        for i,pair in enumerate(self.bands):
            for name,t in zip(('key','value'),pair):
                resources.tensor(f'kv:window.{i}.{name}',t,owner='kv-cache',content='discard')
        self.virtual.register_resources(resources)
        resources.contract('attention_windows',dict(version=2,windows=list(self.windows),
                           groups=list(self.groups),pages='shared-absolute-window-residency'))

    def close(self):
        super().close()
        self.bands = self.virtual.bands = ()


def layer_views(geometry,windows,spans,bands):
    result = []
    for side in (0,1):
        iters = {span:iter(pair[side].unbind(0)) for span,pair in zip(spans,bands)}
        result.append(LayerViews(next(iters[span]) for span in windows))
    return result
