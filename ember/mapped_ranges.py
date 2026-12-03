"""Immutable union index for a prepared VMM layout (no pointers or owners)."""
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class MappedRangeIndex:
    starts: tuple
    ends: tuple

    def __init__(self, ranges):
        merged = []
        for start, size in sorted(ranges):
            if type(start) is not int or type(size) is not int or start < 0 or size <= 0:
                raise ValueError('invalid mapped range')
            end = start + size
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        object.__setattr__(self, 'starts', tuple(start for start, _ in merged))
        object.__setattr__(self, 'ends', tuple(end for _, end in merged))

    def contains(self, start, end):
        index = bisect_right(self.starts, start) - 1
        return index >= 0 and start < end <= self.ends[index]
