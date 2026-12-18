"""Address reservation and physical KV residency are separate lifetimes.

The scheduler owns page references (including prefix and COW copy pins). Only
zero/one transitions reach this planner. Workers apply group deltas between
completed iterations, retaining the graph's virtual-address lease throughout.
"""
from dataclasses import asdict, dataclass
from math import lcm


@dataclass(frozen=True)
class KVResidencyPlan:
    layers: int
    blocks: int
    block_bytes: int  # One K or V page in one layer.
    granularity: int

    @property
    def chunk_bytes(self):
        # A contiguous token-major slab includes K/V from every layer.
        unit = lcm(2 * self.layers * self.block_bytes, self.granularity)
        return ((32 * 1024**2 + unit - 1) // unit) * unit

    @property
    def blocks_per_group(self):
        return self.chunk_bytes // (2 * self.layers * self.block_bytes)

    @property
    def groups(self):
        return (self.blocks + self.blocks_per_group - 1) // self.blocks_per_group

    @property
    def virtual_bytes(self):
        return self.groups * self.chunk_bytes

    @property
    def group_bytes(self):
        return self.chunk_bytes

    def ranges(self,group):
        return ((group*self.chunk_bytes,self.chunk_bytes),)

    def description(self):
        return {'version': 4, 'layout': 'token-kv-layer-head-dim', **asdict(self),
                'allocation_policy': 'pack-live-physical-groups-v1',
                'blocks_per_group': self.blocks_per_group,
                'virtual_bytes': self.virtual_bytes, 'group_bytes': self.group_bytes,
                'address_lifetime': 'graph', 'physical_lifetime': 'referenced-page-groups',
                'completion_domain': 'serial-worker',
                'initialization': 'write-before-read-except-padding',
                'content_producers': ['model-kv-write', 'cow-valid-prefix-copy'],
                'read_extent': 'page-table-and-last-page-length',
                'zero_groups': [0], 'pinned_groups': [0]}


class KVResidencyTracker:
    def __init__(self, blocks_per_group, *, pinned=1):
        self.blocks_per_group = blocks_per_group
        self.counts = {}
        self.pinned = frozenset(range(pinned))
        self.mapped = set(self.pinned)
        self.dirty = set()
        self.reserved = set()
        self.group_limit = None

    def reserve(self, groups):
        reserved = set(groups)
        self.dirty.update(self.reserved ^ reserved)
        self.reserved = reserved

    def retain(self, block):
        group = block // self.blocks_per_group
        self.counts[group] = self.counts.get(group, 0) + 1
        self.dirty.add(group)

    def drop(self, block):
        group = block // self.blocks_per_group
        self.counts[group] -= 1
        self.dirty.add(group)

    def take(self):
        if self.reserved and self.group_limit is not None:
            spare = sorted(g for g in self.reserved if not self.counts.get(g, 0))
            available = self.group_limit - 1 - sum(g != 0 and n > 0 for g,n in self.counts.items())
            for group in spare[max(0, available):]:
                self.reserved.remove(group)
                self.dirty.add(group)
        commit, release = [], []
        for group in sorted(self.dirty - self.pinned):
            live = self.counts.get(group, 0) > 0 or group in self.reserved
            if live and group not in self.mapped:
                commit.append(group)
                self.mapped.add(group)
            elif not live and group in self.mapped:
                release.append(group)
                self.mapped.remove(group)
        self.dirty.clear()
        return {'commit': commit, 'release': release} if commit or release else None
