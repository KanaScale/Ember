"""Page-major KV planes sharing one scheduler lease and one reserved VA."""
from dataclasses import dataclass
from math import gcd,lcm
from .kv_residency import KVResidencyPlan


@dataclass(frozen=True)
class SplitKVPlan(KVResidencyPlan):
    page: int
    widths: tuple
    group_pages: int

    @classmethod
    def build(cls,geometry,widths,item_bytes,granularity):
        page,layers = geometry.block_size,geometry.layers
        if len(widths)!=2 or min(widths)<1 or sum(widths)!=geometry.kv_heads*geometry.head_dim:
            raise ValueError('invalid split KV plane widths')
        # Each mapping boundary must be aligned in BOTH planes, even when
        # the layer count and the two physical widths are not powers of two.
        stride = page*layers*item_bytes
        unit = lcm(*(granularity//gcd(granularity,stride*w) for w in widths))
        size = unit*stride*sum(widths)
        pages = unit*((32*1024**2+size-1)//size)
        return cls(layers,geometry.blocks,page*item_bytes*sum(widths),granularity,page,widths,pages)

    @property
    def blocks_per_group(self):
        return self.group_pages

    @property
    def chunk_bytes(self):
        return self.block_bytes*self.layers*self.group_pages

    def ranges(self,group):
        first = self.chunk_bytes*self.widths[0]//sum(self.widths)
        second = self.chunk_bytes-first
        return ((group*first,first),(self.groups*first+group*second,second))

    def views(self,storage):
        for (offset,_),width in zip(self.ranges(0),self.widths,strict=True):
            count = self.blocks*self.layers*self.page*width
            data = storage.narrow(0,offset//storage.element_size(),count)
            yield data.view(self.blocks,self.layers,self.page,width).transpose(0,1)

    def write_slots(self,slots):
        return slots+(slots//self.page)*(self.page*(self.layers-1))

    def description(self):
        d = super().description()
        d.update(version=5,layout='plane-page-layer-token-dim',widths=list(self.widths))
        return d
