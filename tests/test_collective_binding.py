"""CPU ABI oracle and transactional registration tests; no CUDA imports."""
from dataclasses import replace
import json
from pathlib import Path
import struct
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.bindings.collective_binding import (COMMUNICATOR_SOURCE_SHA256, CollectiveBinding,
    CollectiveRecipe, CommunicatorResources, PeerRegion, RegistrationReceipt)
from ember.bindings.gemm_calls import TensorView
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec
from experiments.inspect_sglang_tp4_archive import argument_blob, PUSH_SYMBOL


class Lease:
    def __init__(self, scope):
        self.scope, self.live = scope, True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('communicator lease is closed')


class Provider:
    def __init__(self, addresses):
        self.addresses = addresses
        self.released = []

    def allocate(self, spec, scope):
        return Allocation(self.addresses[spec.name], spec.nbytes, object(), scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        self.released.append(allocation.address)


class Registrar:
    def __init__(self):
        self.inputs = None
        self.rollbacks = 0
        self.unregisters = 0
        self.mutate = lambda receipt: receipt
        self.fail_register = False
        self.fail_rollback = False

    def register(self, comm, entries):
        self.inputs = entries
        if self.fail_register:
            raise RuntimeError('partial native IPC failure')
        rows = tuple(tuple(PeerRegion(rank, entry.address + (rank-comm.scope.rank)*0x10000000,
                                      entry.nbytes) for rank in range(4)) for entry in entries)
        return self.mutate(RegistrationReceipt(comm.scope, comm.table.address, rows, True, True))

    def rollback(self, comm):
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError('rollback failed')

    def unregister(self, comm, receipt):
        self.unregisters += 1


class CollectiveBindingTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent/'fixtures'/'sglang-tp4-archive'
        graph = json.loads((root/'graph_0.json').read_text())
        observation = json.loads((root/'ember-tp4-pull-observation.json').read_text())['observation']
        blobs = {('push' if n['params']['function_name'] == PUSH_SYMBOL else 'pull'):
                 argument_blob(n['params']) for n in graph['nodes']}
        self.blobs = blobs
        push = struct.unpack('<QQII6QI4x', blobs['push'])
        pull = struct.unpack('<QIIQ10Q', blobs['pull'])
        self.scope = BindingScope(0, 4, 'tp', 'resources-1', 0, 'context-0', 'pinned-runtime')
        self.addresses = {'pull': pull[0], 'push-in': push[0], 'push-out': push[1]}
        self.sizes = {'pull': pull[1]*16, 'push-in': push[2]*16, 'push-out': push[2]*16}
        self.catalog = self.catalog_for(self.scope, self.addresses)
        self.lease = Lease(self.scope)
        self.comm = CommunicatorResources(self.scope, COMMUNICATOR_SOURCE_SHA256,
            self.lease, True,
            tuple(PeerRegion(i, p, observation['slot_bytes']*8) for i, p in enumerate(observation['push_slots'])),
            PeerRegion(0, observation['epoch'], 8), observation['slot_bytes'],
            PeerRegion(0, observation['table'], observation['table_shape'][0]*32),
            observation['table_shape'][0],
            tuple(PeerRegion(i, p, 64*128) for i, p in enumerate(observation['semaphores'])),
            tuple(PeerRegion(i, p, 1024*1024) for i, p in enumerate(observation['pull_buffers'])),
            push_mc=push[9], semaphore_mc=observation['semaphore_mc'], pull_mc=observation['pull_mc'], pull_blocks=64)
        def view(name):
            return TensorView(name, 0, (self.sizes[name]//2,), (1,))
        self.recipes = (
            CollectiveRecipe('pull-0', 0, 'pull', view('pull'), view('pull'), self.sizes['pull'], 0),
            CollectiveRecipe('push-0', 1, 'push', view('push-in'), view('push-out'), self.sizes['push-in']),
        )
        self.registrar = Registrar()

    def tearDown(self):
        self.catalog.close()

    def catalog_for(self, scope, addresses):
        catalog = ResourceCatalog(scope)
        catalog.materialize([StorageSpec(name, self.sizes[name], 'bfloat16', alignment=16)
                             for name in addresses], Provider(addresses))
        return catalog

    def binding(self, **changes):
        args = dict(recipes=self.recipes, catalog=self.catalog, comm=self.comm, registrar=self.registrar)
        return CollectiveBinding(**(args | changes))

    def test_reconstructs_both_real_fixture_blobs_from_current_resources(self):
        binding = self.binding().prepare()
        self.assertEqual(binding.pack('pull-0'), self.blobs['pull'])
        # PushWorkSpace ends with uint32_t slot_bytes: the final four bytes
        # are C++ alignment padding, not captured semantic state. The fixture
        # contains stack residue there; new bindings deliberately zero it.
        self.assertEqual(binding.pack('push-0')[:76], self.blobs['push'][:76])
        self.assertEqual(binding.pack('push-0')[76:], bytes(4))
        self.assertEqual([(e.address, e.nbytes) for e in self.registrar.inputs],
                         [(self.addresses['pull'], self.sizes['pull'])])
        self.assertEqual(len(binding.pack('push-0')), 80)
        self.assertEqual(len(binding.pack('pull-0')), 104)
        binding.close(drained=True)
        self.assertEqual(self.registrar.unregisters, 1)

    def test_rank_and_current_addresses_change_payload_not_recipe_identity(self):
        original = self.binding().prepare()
        scope = replace(self.scope, rank=1, device=1, context='context-1')
        catalog = self.catalog_for(scope, {k: p+0x20000000 for k, p in self.addresses.items()})
        comm = replace(self.comm, scope=scope, owner=Lease(scope),
                       table=replace(self.comm.table, rank=1, address=self.comm.table.address+0x20000000),
                       epoch=replace(self.comm.epoch, rank=1, address=self.comm.epoch.address+0x20000000))
        candidate = self.binding(catalog=catalog, comm=comm, registrar=Registrar()).prepare()
        self.assertEqual(candidate.sequence_identity, original.sequence_identity)
        self.assertNotEqual(candidate.pack('push-0'), original.pack('push-0'))
        self.assertNotEqual(candidate.pack('pull-0'), original.pack('pull-0'))
        self.assertEqual(struct.unpack_from('<I', candidate.pack('push-0'), 20)[0], 1)
        candidate.close(drained=True)
        original.close(drained=True)
        catalog.close()

    def test_push_only_needs_no_table_or_registrar(self):
        recipe = replace(self.recipes[1], sequence=0)
        comm = replace(self.comm, table=None, table_rows=0, semaphores=(), pull_buffers=())
        binding = self.binding(recipes=(recipe,), comm=comm, registrar=None).prepare()
        self.assertEqual(binding.pack('push-0')[:76], self.blobs['push'][:76])
        self.assertEqual(binding.registration_inputs, ())
        binding.close(drained=True)

    def test_registration_exception_rolls_back_partial_native_work(self):
        self.registrar.fail_register = True
        binding = self.binding()
        with self.assertRaisesRegex(RuntimeError, 'partial native'):
            binding.prepare()
        self.assertEqual(self.registrar.rollbacks, 1)
        with self.assertRaises(ValueError):
            binding.pack('pull-0')

    def test_failed_rollback_preserves_both_errors(self):
        self.registrar.fail_register = self.registrar.fail_rollback = True
        binding = self.binding()
        with self.assertRaises(ExceptionGroup) as caught:
            binding.prepare()
        self.assertEqual(len(caught.exception.exceptions), 2)
        self.registrar.fail_rollback = False
        binding.close()
        self.assertEqual(self.registrar.rollbacks, 2)

    def test_registration_interrupt_rolls_back_and_cannot_retry_or_pack(self):
        def interrupt(comm, entries):
            self.registrar.inputs = entries
            raise KeyboardInterrupt('cancel native registration')
        self.registrar.register = interrupt
        binding = self.binding()
        with self.assertRaises(KeyboardInterrupt):
            binding.prepare()
        self.assertEqual(self.registrar.rollbacks, 1)
        with self.assertRaises(ValueError):
            binding.pack('pull-0')
        with self.assertRaises(ValueError):
            binding.prepare()
        binding.close()

    def test_rejects_wrong_peer_missing_peer_local_address_and_invisible_table(self):
        mutations = (
            lambda r: replace(r, rows=(r.rows[0][:-1],)),
            lambda r: replace(r, rows=((replace(r.rows[0][0], rank=3),)+r.rows[0][1:],)),
            lambda r: replace(r, rows=((replace(r.rows[0][0], address=r.rows[0][0].address+16),)+r.rows[0][1:],)),
            lambda r: replace(r, rows=((replace(r.rows[0][0], nbytes=16),)+r.rows[0][1:],)),
            lambda r: replace(r, visible=False),
            lambda r: replace(r, completed=False),
            lambda r: replace(r, scope=replace(r.scope, generation='stale')),
            lambda r: replace(r, table_address=r.table_address+32),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                registrar = Registrar()
                registrar.mutate = mutate
                with self.assertRaises(ValueError):
                    self.binding(registrar=registrar).prepare()
                self.assertEqual(registrar.rollbacks, 1)

    def test_rejects_invalid_scope_owner_workspace_epoch_and_source(self):
        invalid = (
            replace(self.comm, initialized=False),
            replace(self.comm, registered_rows=1),
            replace(self.comm, source_sha256='0'*64),
            replace(self.comm, scope=replace(self.scope, generation='stale')),
            replace(self.comm, epoch=replace(self.comm.epoch, rank=1)),
            replace(self.comm, epoch=replace(self.comm.epoch, nbytes=4)),
            replace(self.comm, table=replace(self.comm.table, nbytes=32)),
            replace(self.comm, semaphores=(replace(self.comm.semaphores[0], nbytes=128),)+self.comm.semaphores[1:]),
            replace(self.comm, push_slots=(replace(self.comm.push_slots[0], rank=1),)+self.comm.push_slots[1:]),
            replace(self.comm, slot_bytes=16),
        )
        for comm in invalid:
            with self.subTest(comm=comm):
                with self.assertRaises(ValueError):
                    self.binding(comm=comm).prepare()
        self.assertEqual(self.registrar.rollbacks, 0)

    def test_closed_or_revoked_resources_prevent_packing(self):
        binding = self.binding().prepare()
        self.lease.live = False
        with self.assertRaises(ValueError):
            binding.pack('pull-0')
        self.lease.live = True
        self.catalog.close()
        with self.assertRaises(ValueError):
            binding.pack('push-0')
        binding.close(drained=True)

    def test_close_requires_drain_and_is_idempotent(self):
        binding = self.binding()
        with self.assertRaises(ValueError):
            binding.pack('pull-0')
        binding.prepare()
        with self.assertRaises(ValueError):
            binding.close()
        binding.close(drained=True)
        binding.close()
        self.assertEqual(self.registrar.unregisters, 1)
        with self.assertRaises(ValueError):
            binding.pack('pull-0')
        with self.assertRaises(ValueError):
            binding.prepare()

    def test_rejects_recipe_sequence_rows_dtype_geometry_and_alias(self):
        pull, push = self.recipes
        invalid = (
            (replace(pull, sequence=1), push),
            (pull, replace(push, call_id=pull.call_id)),
            (replace(pull, row=1), push),
            (pull, replace(push, row=0)),
            (replace(pull, output=push.output), push),
            (pull, replace(push, output=push.input)),
            (replace(pull, input=replace(pull.input, dtype='float32')), push),
            (replace(pull, nbytes=pull.nbytes-2), push),
            (replace(pull, input=replace(pull.input, stride=(2,))), push),
        )
        for recipes in invalid:
            with self.subTest(recipes=recipes):
                with self.assertRaises(ValueError):
                    self.binding(recipes=recipes).prepare()


if __name__ == '__main__':
    unittest.main()
