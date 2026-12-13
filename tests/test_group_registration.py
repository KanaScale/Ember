"""CPU failure injection for the one-use TP4 group gate; no CUDA/barrier."""

from dataclasses import replace
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.bindings.collective_binding import (
    COMMUNICATOR_SOURCE_SHA256, CollectiveRecipe, CommunicatorResources,
    PeerRegion, RegistrationReceipt,
)
from ember.bindings.gemm_calls import TensorView
from ember.research.group_registration import GroupRegistration, RankRegistration
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec


class Owner:
    def __init__(self, scope):
        self.scope = scope
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('owner is closed')


class Provider:
    def __init__(self, base):
        self.base = base

    def allocate(self, spec, scope):
        return Allocation(self.base + {'input': 0, 'push-in': 0x1000,
                                       'push-out': 0x2000}[spec.name],
                          spec.nbytes, object(), scope)

    def initialize(self, spec, allocation, scope):
        return None

    def release(self, allocation):
        return None


def make_rank(rank):
    scope = BindingScope(rank, 4, 'tp4', 'generation-1', rank,
                         f'context-{rank}', 'pinned-runtime')
    base = 0x10000000 + rank * 0x1000000
    catalog = ResourceCatalog(scope).materialize(
        [StorageSpec(name, 128, 'bfloat16', alignment=16)
         for name in ('input', 'push-in', 'push-out')], Provider(base))
    owner = Owner(scope)
    comm = CommunicatorResources(
        scope, COMMUNICATOR_SOURCE_SHA256, owner, True,
        tuple(PeerRegion(i, 0x30000000 + i * 0x10000, 1024) for i in range(4)),
        PeerRegion(rank, 0x40000000 + rank * 0x1000, 8), 128,
        PeerRegion(rank, 0x50000000 + rank * 0x1000, 8 * 32), 8,
        tuple(PeerRegion(i, 0x60000000 + i * 0x10000, 128) for i in range(4)),
        tuple(PeerRegion(i, 0x70000000 + i * 0x10000, 128) for i in range(4)),
        pull_blocks=1,
    )
    pull = TensorView('input', 0, (64,), (1,))
    recipes = (
        CollectiveRecipe('pull-0', 0, 'pull', pull, pull, 128, 0),
        CollectiveRecipe('push-0', 1, 'push',
                         TensorView('push-in', 0, (64,), (1,)),
                         TensorView('push-out', 0, (64,), (1,)), 128),
    )
    return RankRegistration(scope, recipes, catalog, comm, True)


def gate(ranks):
    return GroupRegistration(ranks, group='tp4', generation='generation-1',
                             compatibility='pinned-runtime')


def receipt(rank_entry, inputs):
    # Each rank's peer virtual addresses may differ; only its own pointer is
    # required to equal the current catalog input.
    rows = tuple(tuple(PeerRegion(peer,
                                 item.address if peer == rank_entry.scope.rank
                                 else 0x80000000 + peer * 0x10000 + item.row * 0x1000,
                                 item.nbytes) for peer in range(4)) for item in inputs)
    return RegistrationReceipt(rank_entry.scope, rank_entry.comm.table.address,
                               rows, True, True)


class GroupRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.ranks = [make_rank(i) for i in range(4)]

    def tearDown(self):
        for entry in self.ranks:
            entry.catalog.close()

    def test_all_current_inputs_then_four_visible_receipts_gate_ready(self):
        group = gate(self.ranks).preflight()
        self.assertFalse(group.ready)
        pending = group.begin_native()
        self.assertEqual(sorted(pending), [0, 1, 2, 3])
        self.assertEqual([x.row for x in pending[2]], [0])
        self.assertEqual(pending[2][0].address,
                         self.ranks[2].catalog.resolve(self.ranks[2].recipes[0].input))
        for entry in self.ranks:
            group.record_native(entry.scope.rank,
                                receipt(entry, pending[entry.scope.rank]))
        group.commit_ready().require_ready()
        group.close(drained=True, graphs_destroyed=True, communicators_closed=True)
        self.assertEqual(group.state, 'closed')

    def test_one_rank_missing_resource_prevents_every_rank_native_entry(self):
        self.ranks[3].catalog.close()
        group = gate(self.ranks)
        with self.assertRaisesRegex(ValueError, 'not live'):
            group.preflight()
        self.assertEqual(group.state, 'aborted')
        with self.assertRaises(ValueError):
            group.begin_native()
        group.close()

    def test_unequal_order_and_pull_row_abort_before_native(self):
        bad = self.ranks[1]
        self.ranks[1] = replace(bad, recipes=tuple(reversed(bad.recipes)))
        group = gate(self.ranks)
        with self.assertRaisesRegex(ValueError, 'unordered'):
            group.preflight()
        self.assertEqual(group.state, 'aborted')
        self.ranks[1] = replace(bad, recipes=(replace(bad.recipes[0], row=1),
                                              bad.recipes[1]))
        with self.assertRaisesRegex(ValueError, 'row order'):
            gate(self.ranks).preflight()

    def test_stale_generation_wrong_owner_and_nonempty_table_rejected(self):
        entry = self.ranks[0]
        self.ranks[0] = replace(entry, scope=replace(entry.scope, generation='old'))
        with self.assertRaisesRegex(ValueError, 'stale'):
            gate(self.ranks).preflight()
        self.ranks[0] = entry
        entry.comm.owner.live = False
        with self.assertRaisesRegex(ValueError, 'owner is closed'):
            gate(self.ranks).preflight()
        entry.comm.owner.live = True
        self.ranks[0] = replace(entry, table_empty=False)
        with self.assertRaisesRegex(ValueError, 'attested empty'):
            gate(self.ranks).preflight()

    def test_group_compatibility_size_and_capacity_must_match(self):
        entry = self.ranks[2]
        self.ranks[2] = replace(entry, scope=replace(entry.scope, compatibility='other'))
        with self.assertRaisesRegex(ValueError, 'scope'):
            gate(self.ranks).preflight()
        self.ranks[2] = replace(entry, recipes=(
            replace(entry.recipes[0], nbytes=64,
                    input=TensorView('input', 0, (32,), (1,)),
                    output=TensorView('input', 0, (32,), (1,))),
            entry.recipes[1],
        ))
        with self.assertRaisesRegex(ValueError, 'sequence differs'):
            gate(self.ranks).preflight()
        self.ranks[2] = replace(entry, comm=replace(entry.comm, table_rows=0))
        with self.assertRaises(ValueError):
            gate(self.ranks).preflight()

    def test_resource_changes_between_preflight_and_native_abort(self):
        group = gate(self.ranks).preflight()
        self.ranks[2].catalog.close()
        with self.assertRaisesRegex(ValueError, 'not live'):
            group.begin_native()
        self.assertEqual(group.state, 'aborted')

    def test_partial_receipts_never_publish_ready(self):
        group = gate(self.ranks).preflight()
        pending = group.begin_native()
        for entry in self.ranks[:3]:
            group.record_native(entry.scope.rank,
                                receipt(entry, pending[entry.scope.rank]))
        with self.assertRaisesRegex(ValueError, 'missing rank'):
            group.commit_ready()
        self.assertEqual(group.state, 'aborted')
        with self.assertRaises(ValueError):
            group.require_ready()

    def test_invisible_or_wrong_local_pointer_aborts_entire_group(self):
        group = gate(self.ranks).preflight()
        pending = group.begin_native()
        entry = self.ranks[0]
        invisible = replace(receipt(entry, pending[0]), visible=False)
        with self.assertRaisesRegex(ValueError, 'invisible'):
            group.record_native(0, invisible)
        self.assertEqual(group.state, 'aborted')
        group = gate(self.ranks).preflight()
        pending = group.begin_native()
        valid = receipt(entry, pending[0])
        wrong = replace(valid, rows=((replace(valid.rows[0][0],
                                            address=valid.rows[0][0].address + 16),)
                                     + valid.rows[0][1:],))
        with self.assertRaisesRegex(ValueError, 'local pointer'):
            group.record_native(0, wrong)
        self.assertEqual(group.state, 'aborted')

    def test_native_phase_requires_explicit_group_cleanup_even_after_abort(self):
        group = gate(self.ranks).preflight()
        group.begin_native()
        group.abort('partial IPC failure')
        with self.assertRaisesRegex(ValueError, 'drain'):
            group.close(drained=True, graphs_destroyed=True)
        self.assertEqual(group.state, 'aborted')
        group.close(drained=True, graphs_destroyed=True, communicators_closed=True)
        with self.assertRaises(ValueError):
            group.preflight()

    def test_readiness_expires_when_owner_dies(self):
        group = gate(self.ranks).preflight()
        pending = group.begin_native()
        for entry in self.ranks:
            group.record_native(entry.scope.rank,
                                receipt(entry, pending[entry.scope.rank]))
        group.commit_ready()
        self.ranks[1].comm.owner.live = False
        with self.assertRaisesRegex(ValueError, 'owner is closed'):
            group.require_ready()
        self.assertEqual(group.state, 'aborted')


if __name__ == '__main__':
    unittest.main()
