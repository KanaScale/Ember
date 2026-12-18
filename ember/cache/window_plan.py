"""Window-group storage. Logical pages stay absolute across graph replays."""
from dataclasses import dataclass
from math import gcd, lcm

from .kv_residency import KVResidencyPlan, KVResidencyTracker
from .prefix_cache import PrefixCache


@dataclass(frozen=True)
class WindowPlan(KVResidencyPlan):
    windows: tuple
    spans: tuple
    widths: tuple
    pages: int

    @classmethod
    def build(cls, geometry, windows, item_bytes, granularity):
        windows = tuple(windows)
        if len(windows)!=geometry.layers or not any(windows) or min(windows)<0:
            raise ValueError('physical window groups require per-layer window sizes')
        spans = tuple(sorted(set(windows)))
        widths = tuple(windows.count(w) for w in spans)
        block = geometry.block_size*geometry.kv_heads*geometry.head_dim*item_bytes
        # Independently mappable subranges inside one graph address lease.
        quantum = lcm(*(granularity//gcd(granularity,2*block*n) for n in widths))
        unit = quantum*2*block*geometry.layers
        pages = quantum*((32*1024**2+unit-1)//unit)
        return cls(geometry.layers,geometry.blocks,block,granularity,windows,spans,widths,pages)

    @classmethod
    def restore(cls,record,geometry,windows,item_bytes,granularity):
        # The SAVE supplied the group widths, aligned page quantum and layout.
        # Validate geometry before reserving any address in this process.
        block = geometry.block_size*geometry.kv_heads*geometry.head_dim*item_bytes
        spans = tuple(record['spans'])
        widths = tuple(record['widths'])
        pages = record['blocks_per_group']
        result = cls(geometry.layers,geometry.blocks,block,granularity,tuple(windows),
                     spans,widths,pages)
        if (spans!=tuple(sorted(set(windows))) or widths!=tuple(windows.count(w) for w in spans)
                or pages<=0 or any(size%granularity for _,size in result.ranges(0))
                or record!=result.description()):
            raise ValueError('saved window plan differs from model or device')
        return result

    @property
    def chunk_bytes(self):
        return self.pages*self.layers*self.block_bytes*2

    def ranges(self,group):
        start = 0
        regions = []
        for n in self.widths:
            size = 2*n*self.pages*self.block_bytes
            regions.append((start+group*size,size))
            start += self.groups*size
        return tuple(regions)

    def description(self):
        result = super().description()
        result.update(version=6,layout='window-token-kv-layer-head-dim',
                      windows=list(self.windows),spans=list(self.spans),widths=list(self.widths),
                      physical_lifetime='active-window-and-copy-pins',expired='shared-zero-readonly')
        return result

    def views(self,storage,g):
        # Layer order can differ from storage order. Compute the aliases once.
        planes = []
        for (offset,_),n in zip(self.ranges(0),self.widths):
            size = n*g.total_slots*g.kv_heads*g.head_dim
            data = storage.narrow(0,offset//storage.element_size(),2*size)
            k,v = data.view(g.total_slots,2,n,g.kv_heads,g.head_dim).unbind(1)
            planes.append((k.transpose(0,1),v.transpose(0,1)))
        return planes


class WindowPrefix(PrefixCache):
    """A missing historical page matters only if it lies in the matched tail."""
    def publish(self,tokens,blocks):
        if tokens and tuple(tokens[:self.page_size]) not in self.root.children:
            # A freshly written branch may age out before the very next
            # admission has a chance to match its first page.
            self.allocator.residency.new_stem = blocks[0]
        super().publish(tokens,blocks)

    def match(self,tokens,*,after=0,record=True):
        match = super().match(tokens,after=after,record=False)
        n,blocks = match
        if n and not self.allocator.residency.reusable(n,blocks):
            return 0,()
        if not after and 0<n<self.page_size:
            # At most one repeatedly shared short stem. This never adds
            # a logical page reference or prevents whole-slab eviction.
            self.allocator.residency.stem = blocks[0]
        if record and n:
            return super().match(tokens,after=after)
        return match


class WindowTracker(KVResidencyTracker):
    """Retire cold parts of a slab independently of full-history references."""
    def __init__(self,scheduler,plan):
        super().__init__(plan['blocks_per_group'])
        self.scheduler = scheduler
        self.page = scheduler.block_size
        self.bands = [(i,w) for i,w in enumerate(plan['spans']) if w]
        self.warm = {i:{} for i,_ in self.bands}
        self.invalid = {i:set() for i,_ in self.bands}
        self.cold = set()
        self.candidates = set()
        self.wake = set()
        self.copy_pins = set()
        self.stem = self.new_stem = None
        self.retired = self.reactivated = 0

    def retain(self,block):
        super().retain(block)
        group = block//self.blocks_per_group
        for i,_ in self.bands:
            self.warm[i].setdefault(group,set()).add(block)
            self.invalid[i].discard(block)
            self.candidates.discard((i,group))
            if (i,group) in self.cold:
                self.wake.add((i,group))

    def drop(self,block):
        super().drop(block)
        if self.new_stem==block:
            self.new_stem = None
        if self.stem==block:
            self.stem = None
        group = block//self.blocks_per_group
        for i,_ in self.bands:
            self.invalid[i].discard(block)
            self._expire(i,group,block)

    def _expire(self,i,group,block):
        active = self.warm[i].get(group)
        if active and block in active:
            active.remove(block)
            if not active:
                del self.warm[i][group]
                if group and self.counts[group] and (i,group) not in self.cold:
                    self.candidates.add((i,group))

    def reusable(self,length,blocks):
        for i,span in self.bands:
            start = max(0,length-span)//self.page
            if not self.invalid[i].isdisjoint(blocks[start:]):
                return False
        return True

    def _advance(self):
        for request in self.scheduler._active.values():
            for i,span in self.bands:
                stop = (request.processed-span)//self.page
                if stop<=0:
                    continue
                cursor = getattr(request,'window_cursor',None)
                if cursor is None:
                    cursor = request.window_cursor = {}
                start = cursor.get(i,0)
                if stop>start:
                    for block in request.blocks[start:stop]:
                        self._expire(i,block//self.blocks_per_group,block)
                    cursor[i] = stop

    def _protected(self):
        # The same prefix can be at different positions in concurrent rows.
        pins = {(i,b//self.blocks_per_group) for b in self.copy_pins for i,_ in self.bands}
        for b in (self.stem,self.new_stem):
            if b is not None:
                pins.update((i,b//self.blocks_per_group) for i,_ in self.bands)
        if self.candidates<=pins:
            return pins
        for request in self.scheduler._active.values():
            for i,span in self.bands:
                start = max(0,request.processed-span)//self.page
                pins.update((i,b//self.blocks_per_group) for b in request.blocks[start:])
        return pins

    def take(self):
        self._advance()
        delta = super().take() or {'commit':[], 'release':[]}
        for group in delta['release']:
            for i,_ in self.bands:
                key = i,group
                self.cold.discard(key)
                self.wake.discard(key)
                self.candidates.discard(key)
        if self.wake:
            delta['restore_windows'] = sorted(self.wake)
            self.cold.difference_update(self.wake)
            self.reactivated += len(self.wake)
            self.wake.clear()
        if self.candidates:
            retire = []
            for i,group in sorted(self.candidates-self._protected()):
                self.candidates.remove((i,group))
                if not self.counts[group] or group not in self.mapped:
                    continue
                self.cold.add((i,group))
                begin = group*self.blocks_per_group
                self.invalid[i].update(range(begin,begin+self.blocks_per_group))
                retire.append((i,group))
            if retire:
                self.retired += len(retire)
                delta['retire_windows'] = retire
        return delta if any(delta.values()) else None
