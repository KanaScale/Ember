"""CPU contract for shared layout and independent current-rank VMM mapping."""

from pathlib import Path
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_activation_layout import (
    FINAL_OFFSET, REGION_BASE, REGION_BYTES, START_OFFSET, Graph63ActivationArena,
    materialize_graph63_activations,
)


LAYOUT = (Path(__file__).resolve().parents[1] / 'experiments/results/'
          'local-2026-11-30-graph63-semantic-recipe/shared-region-layout.json').read_bytes()


class Lease:
    region_base = REGION_BASE
    region_nbytes = REGION_BYTES

    def __init__(self, scope):
        self.scope = scope
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('expired VMM lease')


class Ops:
    def __init__(self, cursor=START_OFFSET):
        self.cursor = cursor
        self.calls = []

    def get_current_alloc_offset(self):
        return self.cursor

    def preallocate_ranges(self, ranges, final):
        self.calls.append((ranges, final))
        return True

    def set_current_alloc_offset(self, offset):
        self.cursor = offset


class SharedActivationLayoutTest(unittest.TestCase):
    def scope(self, rank):
        return BindingScope(rank, 4, 'tp4', 'g1', rank, 'ctx', 'qwen3-graph63')

    def test_two_ranks_map_independently_and_hold_current_lease(self):
        results = []
        for rank in (0, 2):
            scope = self.scope(rank)
            lease, ops = Lease(scope), Ops()
            arena = materialize_graph63_activations(LAYOUT, scope=scope,
                                                     lease=lease, ops=ops)
            self.assertEqual(len(ops.calls), 1)
            self.assertEqual(len(ops.calls[0][0]), 37)
            self.assertEqual(ops.calls[0][1], FINAL_OFFSET)
            self.assertEqual(ops.cursor, FINAL_OFFSET)
            self.assertEqual(arena.resolve(START_OFFSET, 16), REGION_BASE + START_OFFSET)
            results.append(arena)
            lease.live = False
            with self.assertRaisesRegex(ValueError, 'expired'):
                arena.resolve(START_OFFSET, 16)
        self.assertIsNot(results[0].lease, results[1].lease)

    def test_layout_cursor_and_unmapped_extent_fail_closed(self):
        scope, lease = self.scope(1), Lease(self.scope(1))
        with self.assertRaisesRegex(ValueError, 'unqualified'):
            materialize_graph63_activations(LAYOUT + b' ', scope=scope,
                                            lease=lease, ops=Ops())
        ops = Ops(START_OFFSET + 1)
        with self.assertRaisesRegex(ValueError, 'layout start'):
            materialize_graph63_activations(LAYOUT, scope=scope,
                                            lease=lease, ops=ops)
        self.assertFalse(ops.calls)
        arena = materialize_graph63_activations(LAYOUT, scope=scope,
                                                lease=lease, ops=Ops())
        partial = Graph63ActivationArena(scope, lease,
                                         ((START_OFFSET, 2), (START_OFFSET + 4, 2)))
        with self.assertRaisesRegex(ValueError, 'unmapped'):
            partial.resolve(START_OFFSET, 6)
        with self.assertRaisesRegex(ValueError, 'extent'):
            arena.resolve(FINAL_OFFSET - 4, 8)

    def test_sparse_mapper_must_leave_cursor_for_explicit_advance(self):
        class WrongMapper(Ops):
            def preallocate_ranges(self, ranges, final):
                self.cursor = final
                return True

        scope = self.scope(0)
        with self.assertRaisesRegex(RuntimeError, 'unexpectedly moved cursor'):
            materialize_graph63_activations(LAYOUT, scope=scope,
                                            lease=Lease(scope), ops=WrongMapper())


if __name__ == '__main__':
    unittest.main()
