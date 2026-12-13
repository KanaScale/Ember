"""Map the qualified shared TP4 VMM layout before capture-free graph binding.

The layout is common graph structure.  The current process supplies the VMM
region, mapping API and lease; this module never reads a target-rank archive.
"""

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

from ember.bindings.binding_identity import BindingScope


LAYOUT_SHA256 = '4643f5709237d30503fbe951173d5c3f51aefcbee9cfde3ef85a1432ac0170b9'
REGION_BASE = 0x600000000000
REGION_BYTES = 256 * 1024**3
START_OFFSET = 61943578624
FINAL_OFFSET = 62688067584


@dataclass(frozen=True)
class Graph63ActivationArena:
    scope: BindingScope
    lease: object
    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        object.__setattr__(self, 'ranges', tuple(tuple(pair) for pair in self.ranges))

    @cached_property
    def range_index(self):
        from ember.resources.mapped_ranges import MappedRangeIndex
        return MappedRangeIndex(self.ranges)

    def resolve(self, offset: int, extent: int) -> int:
        self.scope.validate()
        self.scope.require_same(getattr(self.lease, 'scope', None))
        if self.lease.require_live(self.scope) is not None:
            raise ValueError('invalid current VMM owner receipt')
        if (type(offset) is not int or type(extent) is not int or extent <= 0
                or offset < START_OFFSET or offset + extent > FINAL_OFFSET):
            raise ValueError('invalid graph-63 activation extent')
        if self.range_index.contains(offset, offset + extent):
            return REGION_BASE + offset
        raise ValueError('activation extent crosses an unmapped VMM range')


def materialize_graph63_activations(layout_bytes: bytes, *, scope: BindingScope,
                                    lease, ops) -> Graph63ActivationArena:
    """Use Foundry's existing range mapper with a current rank VMM lease.

    Call at the preallocation point after deterministic model setup, before
    any graph binding.  A failed mapping requires stopping this worker; the
    mapper cannot promise to undo partial CUDA VMM changes.
    """
    if (not isinstance(scope, BindingScope) or not isinstance(layout_bytes, bytes)
            or hashlib.sha256(layout_bytes).hexdigest() != LAYOUT_SHA256):
        raise ValueError('unqualified shared graph-63 VMM layout')
    scope.validate()
    if scope.world_size != 4 or scope.rank not in range(4):
        raise ValueError('graph-63 activation layout requires TP4')
    scope.require_same(getattr(lease, 'scope', None))
    if (getattr(lease, 'region_base', None) != REGION_BASE or
            getattr(lease, 'region_nbytes', None) != REGION_BYTES or
            not callable(getattr(lease, 'require_live', None)) or
            lease.require_live(scope) is not None):
        raise ValueError('current rank has no pinned VMM region')
    if (not callable(getattr(ops, 'get_current_alloc_offset', None)) or
            not callable(getattr(ops, 'preallocate_ranges', None)) or
            not callable(getattr(ops, 'set_current_alloc_offset', None))):
        raise ValueError('current Foundry VMM mapper required')
    layout = json.loads(layout_bytes)
    if (set(layout) != {'start_offset', 'final_alloc_offset', 'live_ranges',
                        'capture_loop_version'} or
            layout['start_offset'] != START_OFFSET or
            layout['final_alloc_offset'] != FINAL_OFFSET or
            layout['capture_loop_version'] != 2 or
            not isinstance(layout['live_ranges'], list)):
        raise ValueError('graph-63 layout schema or cursor changed')
    ranges = []
    end = 0
    for pair in layout['live_ranges']:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(v) is not int for v in pair)):
            raise ValueError('invalid VMM range')
        start, size = pair
        if start < end or size <= 0 or start + size > FINAL_OFFSET:
            raise ValueError('overlapping or out-of-region VMM range')
        ranges.append((start, size))
        end = start + size
    if not ranges or ops.get_current_alloc_offset() != START_OFFSET:
        raise ValueError('current rank did not reach the shared layout start')
    remaining = [(off, size) for off, size in ranges
                 if off + size > START_OFFSET and off < FINAL_OFFSET]
    if not remaining or ops.preallocate_ranges(remaining, FINAL_OFFSET) is not True:
        raise RuntimeError('graph-63 current VMM materialization failed; stop worker')
    # The qualified Foundry v2 mapper backs sparse ranges but deliberately
    # leaves the cursor at START_OFFSET. LOAD replays allocations through the
    # span; this capture-free path has no replay, so it must reserve the span.
    if ops.get_current_alloc_offset() != START_OFFSET:
        raise RuntimeError('graph-63 VMM mapper unexpectedly moved cursor; stop worker')
    ops.set_current_alloc_offset(FINAL_OFFSET)
    if ops.get_current_alloc_offset() != FINAL_OFFSET or lease.require_live(scope) is not None:
        raise RuntimeError('graph-63 VMM cursor or lease changed; stop worker')
    return Graph63ActivationArena(scope, lease, tuple(ranges))
