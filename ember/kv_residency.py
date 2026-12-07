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
    def __init__(self, blocks_per_group):
        self.blocks_per_group = blocks_per_group
        self.counts = {}
        self.mapped = {0}
        self.dirty = set()

    def retain(self, block):
        group = block // self.blocks_per_group
        self.counts[group] = self.counts.get(group, 0) + 1
        self.dirty.add(group)

    def drop(self, block):
        group = block // self.blocks_per_group
        self.counts[group] -= 1
        self.dirty.add(group)

    def take(self):
        commit, release = [], []
        for group in sorted(self.dirty - {0}):
            live = self.counts[group] > 0
            if live and group not in self.mapped:
                commit.append(group)
                self.mapped.add(group)
            elif not live and group in self.mapped:
                release.append(group)
                self.mapped.remove(group)
        self.dirty.clear()
        return {'commit': commit, 'release': release} if commit or release else None
