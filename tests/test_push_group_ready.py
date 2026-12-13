"""CPU contract tests for the graph 63 TP4 push Ready gate; no CUDA imports."""
from dataclasses import replace
import struct
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.bindings.collective_binding import (COMMUNICATOR_SOURCE_SHA256, CollectiveBinding,
    CollectiveRecipe, CommunicatorResources, PeerRegion)
from ember.bindings.gemm_calls import TensorView
from ember.research.push_group_ready import (PushGraphReceipt, PushGroupReady, PushRank,
    PushWorkspaceReceipt)
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec


class Owner:
    def __init__(self, scope):
        self.scope, self.live = scope, True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('closed owner')


class Provider:
    def __init__(self, addresses):
        self.addresses = addresses

    def allocate(self, spec, scope):
        return Allocation(self.addresses[spec.name], spec.nbytes, object(), scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        pass


class PushGroupReadyTest(unittest.TestCase):
    def setUp(self):
        self.catalogs = []
        self.bindings = []
        self.ranks = [self.make_rank(rank) for rank in range(4)]

    def tearDown(self):
        for binding in self.bindings:
            binding.close(drained=True)
        for catalog in self.catalogs:
            catalog.close()

    def make_rank(self, rank, *, generation='gen-1', recipes=None):
        scope = BindingScope(rank, 4, 'tp', generation, rank, f'context-{rank}', 'fixed-fork')
        base = 0x1000000000 + rank * 0x100000000
        catalog = ResourceCatalog(scope)
        catalog.materialize((StorageSpec('input', 10240, 'bfloat16', 16),
                             StorageSpec('output', 10240, 'bfloat16', 16)),
                            Provider({'input': base, 'output': base + 0x10000}))
        self.catalogs.append(catalog)
        owner = Owner(scope)
        slots = tuple(PeerRegion(i, base + 0x100000 + i * 0x20000, 16384 * 8)
                      for i in range(4))
        epoch = PeerRegion(rank, base + 0x200000, 8)
        comm = CommunicatorResources(scope, COMMUNICATOR_SOURCE_SHA256,
            owner, True, push_slots=slots, epoch=epoch, slot_bytes=16384,
            push_mc=base + 0x300000)
        view_in = TensorView('input', 0, (5120,), (1,))
        view_out = TensorView('output', 0, (5120,), (1,))
        if recipes is None:
            recipes = tuple(CollectiveRecipe(f'push-{i:03d}', i, 'push',
                view_in, view_out, 10240) for i in range(129))
        binding = CollectiveBinding(recipes, catalog, comm, None).prepare()
        self.bindings.append(binding)
        workspace = PushWorkspaceReceipt(scope, owner, slots, epoch, 16384,
            comm.push_mc, 0, True, True, True, True, True, True, 0)
        return PushRank(binding, workspace)

    def gate(self, ranks=None, mode='cpu-test'):
        return PushGroupReady(self.ranks if ranks is None else ranks,
            group='tp', generation='gen-1', compatibility='fixed-fork',
            template_identity='a' * 64, mode=mode)

    def graph_receipt(self, gate, rank, **changes):
        scope = self.ranks[rank].binding.comm.scope
        receipt = PushGraphReceipt(scope, Owner(scope), gate.template_identity,
            gate.sequence_identity, gate.mode, True)
        return replace(receipt, **changes)

    def test_four_rank_cpu_preflight_and_ready(self):
        gate = self.gate().preflight()
        packed = gate.begin_build()
        self.assertEqual(set(packed), set(range(4)))
        for rank, blobs in packed.items():
            self.assertEqual(len(blobs), 129)
            self.assertEqual(len(blobs[0]), 80)
            self.assertEqual(struct.unpack('<QQII6QI4x', blobs[0])[2:4], (640, rank))
            gate.record_materialized(rank, self.graph_receipt(gate, rank))
        ready = gate.commit_ready()
        self.assertEqual(ready['mode'], 'cpu-test')
        self.assertEqual(ready['ranks'], (0, 1, 2, 3))
        gate.require_ready()
        with self.assertRaisesRegex(ValueError, 'drain'):
            gate.close(communicators_closed=True)
        gate.close(drained=True, graphs_destroyed=True, communicators_closed=True)
        gate.close()
        with self.assertRaises(ValueError):
            gate.require_ready()

    def test_rejects_missing_duplicate_and_stale_rank(self):
        for ranks in (self.ranks[:-1], self.ranks[:-1] + [self.ranks[0]]):
            with self.subTest(ranks=len(ranks)):
                gate = self.gate(ranks)
                with self.assertRaises(ValueError):
                    gate.preflight()
                self.assertEqual(gate.state, 'aborted')
        stale = self.make_rank(3, generation='gen-2')
        gate = self.gate(self.ranks[:3] + [stale])
        with self.assertRaisesRegex(ValueError, 'stale'):
            gate.preflight()
        with self.assertRaisesRegex(ValueError, 'communicator close'):
            gate.close()
        gate.close(communicators_closed=True)

    def test_rejects_sequence_mismatch_and_pull(self):
        base = self.ranks[3].binding.recipes
        changed = list(base)
        changed[50] = replace(changed[50], call_id='different-call')
        wrong = self.make_rank(3, recipes=changed)
        with self.assertRaisesRegex(ValueError, 'sequence'):
            self.gate(self.ranks[:3] + [wrong]).preflight()
        # A mixed push/pull binding can prepare with a registrar only; the gate
        # rejects it before any pull table can be treated as push-only state.
        pulled = list(base)
        pulled[50] = replace(pulled[50], algorithm='pull', row=0,
                             output=pulled[50].input)
        self.ranks[3].binding.recipes = tuple(pulled)
        with self.assertRaises(ValueError):
            self.gate().preflight()

    def test_rejects_missing_or_partial_workspace_and_table(self):
        original = self.ranks[2]
        bad = (None, replace(original.workspace, finalized=False),
               replace(original.workspace, peer_visible=False),
               replace(original.workspace, epoch_ready=False),
               replace(original.workspace, pending_rows=1),
               replace(original.workspace, table_empty=False),
               replace(original.workspace, owner=object()),
               replace(original.workspace, phase=1))
        for receipt in bad:
            with self.subTest(receipt=receipt):
                ranks = self.ranks.copy()
                ranks[2] = PushRank(original.binding, receipt)
                with self.assertRaises(ValueError):
                    self.gate(ranks).preflight()
        self.ranks[2].binding.comm = replace(original.binding.comm, registered_rows=1)
        with self.assertRaisesRegex(ValueError, 'table'):
            self.gate().preflight()

    def test_closed_owner_or_catalog_cannot_pass_preflight_or_ready(self):
        self.ranks[0].binding.comm.owner.live = False
        with self.assertRaisesRegex(ValueError, 'closed owner'):
            self.gate().preflight()
        self.ranks[0].binding.comm.owner.live = True
        gate = self.gate().preflight()
        self.catalogs[1].close()
        with self.assertRaises(ValueError):
            gate.begin_build()
        self.assertEqual(gate.state, 'aborted')
        with self.assertRaises(ValueError):
            gate.preflight()

    def test_replaced_comm_object_with_same_addresses_is_not_current_lease(self):
        gate = self.gate().preflight()
        binding = self.ranks[0].binding
        binding.comm = replace(binding.comm)
        with self.assertRaisesRegex(ValueError, 'changed'):
            gate.begin_build()
        self.assertEqual(gate.state, 'aborted')

    def test_rejects_recipe_view_swap_before_and_after_preflight(self):
        binding = self.ranks[0].binding
        original = binding.recipes
        changed = list(original)
        changed[0] = replace(changed[0], input=changed[0].output,
                             output=changed[0].input)
        binding.recipes = tuple(changed)
        with self.assertRaises(ValueError):
            self.gate().preflight()
        binding.recipes = original

        gate = self.gate().preflight()
        binding.recipes = tuple(changed)
        with self.assertRaises(ValueError):
            gate.begin_build()
        self.assertEqual(gate.state, 'aborted')

    def test_rejects_same_address_recipe_view_replacement(self):
        binding = self.ranks[0].binding
        changed = list(binding.recipes)
        changed[0] = replace(changed[0], input=replace(changed[0].input,
            shape=(2560, 2), stride=(2, 1)))
        binding.recipes = tuple(changed)
        with self.assertRaises(ValueError):
            self.gate().preflight()

    def test_mode_and_template_identity_cannot_be_promoted(self):
        gate = self.gate().preflight()
        with self.assertRaises(AttributeError):
            gate.mode = 'cuda'
        with self.assertRaises(AttributeError):
            gate.template_identity = 'b' * 64
        gate._mode = 'cuda'  # Even a private-field bypass fails closed.
        with self.assertRaisesRegex(ValueError, 'mode changed'):
            gate.begin_build()
        self.assertEqual(gate.state, 'aborted')

        gate = self.gate().preflight()
        gate._template_identity = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'identity'):
            gate.begin_build()
        self.assertEqual(gate.state, 'aborted')

    def test_partial_or_mismatched_materialization_aborts_and_requires_cleanup(self):
        gate = self.gate().preflight()
        gate.begin_build()
        gate.record_materialized(0, self.graph_receipt(gate, 0))
        with self.assertRaisesRegex(ValueError, 'missing rank'):
            gate.commit_ready()
        self.assertEqual(gate.state, 'aborted')
        with self.assertRaises(ValueError):
            gate.close(drained=True, graphs_destroyed=True)
        gate.close(drained=True, graphs_destroyed=True, communicators_closed=True)

        gate = self.gate(mode='cuda').preflight()
        gate.begin_build()
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            gate.record_materialized(0, self.graph_receipt(gate, 0, mode='cpu-test'))
        self.assertEqual(gate.state, 'aborted')
        gate.close(drained=True, graphs_destroyed=True, communicators_closed=True)

    def test_graph_owner_revocation_prevents_ready(self):
        gate = self.gate().preflight()
        gate.begin_build()
        receipts = [self.graph_receipt(gate, i) for i in range(4)]
        for i, receipt in enumerate(receipts):
            gate.record_materialized(i, receipt)
        receipts[3].owner.live = False
        with self.assertRaisesRegex(ValueError, 'closed owner'):
            gate.commit_ready()
        self.assertEqual(gate.state, 'aborted')

    def test_current_packed_requires_begun_build_and_returns_current_rank_bytes(self):
        gate = self.gate()
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_packed(0, 0, 'push-000')
        gate.preflight()
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_packed(0, 0, 'push-000')
        packed = gate.begin_build()
        for rank, sequence in ((0, 0), (1, 64), (2, 128), (3, 9)):
            blob = gate.current_packed(rank, sequence, f'push-{sequence:03d}')
            self.assertIsInstance(blob, bytes)
            self.assertEqual(len(blob), 80)
            self.assertEqual(blob, packed[rank][sequence])
            self.assertEqual(struct.unpack_from('<I', blob, 20)[0], rank)

    def test_current_packed_rejects_wrong_rank_sequence_or_call(self):
        for rank, sequence, call_id in ((4, 0, 'push-000'),
                                        (True, 0, 'push-000'),
                                        (0, -1, 'push-000'),
                                        (0, 129, 'push-129'),
                                        (0, 1, 'push-000'),
                                        (0, 0, 'push-001')):
            with self.subTest(rank=rank, sequence=sequence, call_id=call_id):
                gate = self.gate().preflight()
                gate.begin_build()
                with self.assertRaises(ValueError):
                    gate.current_packed(rank, sequence, call_id)
                self.assertEqual(gate.state, 'aborted')

    def test_current_packed_rechecks_recipe_owner_and_epoch(self):
        for change in ('recipe', 'owner', 'epoch'):
            with self.subTest(change=change):
                gate = self.gate().preflight()
                gate.begin_build()
                if change == 'recipe':
                    binding = self.ranks[0].binding
                    original = binding.recipes
                    changed = list(original)
                    changed[0] = replace(changed[0], input=changed[0].output,
                                         output=changed[0].input)
                    binding.recipes = tuple(changed)
                elif change == 'owner':
                    self.ranks[1].binding.comm.owner.live = False
                else:
                    binding = self.ranks[2].binding
                    old_comm = binding.comm
                    binding.comm = replace(old_comm, epoch=replace(old_comm.epoch,
                        address=old_comm.epoch.address + 8))
                try:
                    with self.assertRaises(ValueError):
                        gate.current_packed(3, 12, 'push-012')
                    self.assertEqual(gate.state, 'aborted')
                finally:
                    if change == 'recipe':
                        binding.recipes = original
                    elif change == 'owner':
                        self.ranks[1].binding.comm.owner.live = True
                    else:
                        binding.comm = old_comm

    def test_current_packed_rejects_mode_template_and_abort(self):
        for change in ('mode', 'template'):
            with self.subTest(change=change):
                gate = self.gate().preflight()
                gate.begin_build()
                if change == 'mode':
                    gate._mode = 'cuda'
                else:
                    gate._template_identity = 'b' * 64
                with self.assertRaises(ValueError):
                    gate.current_packed(0, 0, 'push-000')
                self.assertEqual(gate.state, 'aborted')
        gate = self.gate().preflight()
        gate.begin_build()
        gate.abort('external coordinator failed')
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_packed(0, 0, 'push-000')
        gate.state = 'building'
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_packed(0, 0, 'push-000')
        gate.state = 'aborted'
        gate.close(drained=True, graphs_destroyed=True, communicators_closed=True)
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_packed(0, 0, 'push-000')

    def test_current_packed_after_ready_checks_graph_owners(self):
        gate = self.gate().preflight()
        gate.begin_build()
        receipts = [self.graph_receipt(gate, rank) for rank in range(4)]
        for rank, receipt in enumerate(receipts):
            gate.record_materialized(rank, receipt)
        gate.commit_ready()
        self.assertEqual(len(gate.current_packed(2, 3, 'push-003')), 80)
        receipts[0].owner.live = False
        with self.assertRaisesRegex(ValueError, 'closed owner'):
            gate.current_packed(2, 3, 'push-003')
        self.assertEqual(gate.state, 'aborted')

    def test_current_scope_requires_build_and_returns_rank_scope(self):
        gate = self.gate()
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_scope(0)
        gate.preflight()
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_scope(0)
        gate.begin_build()
        for rank in range(4):
            self.assertEqual(gate.current_scope(rank),
                             self.ranks[rank].binding.comm.scope)

    def test_current_scope_wrong_rank_and_owner_change_abort(self):
        for rank in (-1, 4, True):
            with self.subTest(rank=rank):
                gate = self.gate().preflight()
                gate.begin_build()
                with self.assertRaisesRegex(ValueError, 'rank'):
                    gate.current_scope(rank)
                self.assertEqual(gate.state, 'aborted')
        gate = self.gate().preflight()
        gate.begin_build()
        self.ranks[3].binding.comm.owner.live = False
        with self.assertRaisesRegex(ValueError, 'closed owner'):
            gate.current_scope(0)
        self.assertEqual(gate.state, 'aborted')
        self.ranks[3].binding.comm.owner.live = True

    def test_current_scope_rechecks_recipe_mode_and_abort(self):
        gate = self.gate().preflight()
        gate.begin_build()
        binding = self.ranks[1].binding
        original = binding.recipes
        changed = list(original)
        changed[0] = replace(changed[0], input=changed[0].output,
                             output=changed[0].input)
        binding.recipes = tuple(changed)
        with self.assertRaises(ValueError):
            gate.current_scope(0)
        self.assertEqual(gate.state, 'aborted')
        binding.recipes = original

        gate = self.gate().preflight()
        gate.begin_build()
        gate._mode = 'cuda'
        with self.assertRaisesRegex(ValueError, 'mode changed'):
            gate.current_scope(0)
        self.assertEqual(gate.state, 'aborted')

        gate = self.gate().preflight()
        gate.begin_build()
        gate.abort('external failure')
        gate.state = 'building'
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_scope(0)
        gate.state = 'aborted'
        gate.close(drained=True, graphs_destroyed=True, communicators_closed=True)
        with self.assertRaisesRegex(ValueError, 'begun'):
            gate.current_scope(0)


if __name__ == '__main__':
    unittest.main()
