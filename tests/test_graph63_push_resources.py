import unittest
from types import SimpleNamespace

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_push_resources import current_graph63_push_resources


class Storage:
    def __init__(self, base, size):
        self.base, self.size, self._cdata = base, size, base + 1

    def data_ptr(self):
        return self.base

    def nbytes(self):
        return self.size


class Tensor:
    def __init__(self, base, shape, dtype, width, phase=0):
        self.shape = shape
        self.dtype = 'torch.' + dtype
        self.device = 'cuda:1'
        self.width = width
        self.phase = phase
        self.storage = Storage(base, width * self.numel())

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return self.storage.base

    def storage_offset(self):
        return 0

    def element_size(self):
        return self.width

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def stride(self):
        return (self.shape[1], 1) if len(self.shape) == 2 else (1,)

    def item(self):
        return self.phase


def setup():
    scope = BindingScope(1, 4, 'tp-group', 'generation-1', 1,
                         'cucontext:2001', 'qwen3-bf16')
    slots = [Tensor(0x10000 + rank * 0x10000, (8, 1280), 'uint8', 1)
             for rank in range(4)]
    epoch = Tensor(0x80000, (1,), 'int64', 8)
    data = SimpleNamespace(push_slots=slots, push_mc=None)
    control = SimpleNamespace(epoch=epoch)
    capacity = SimpleNamespace(push_slot_bytes=1280)
    owner = object()
    workspace = SimpleNamespace(_symm_owner=owner, _data=data, _control=control,
        _capacity=capacity, data=data, control=control, capacity=capacity)
    workspace._graph63_finalized = (owner, data, control, capacity)
    comm = SimpleNamespace(rank=1, world_size=4,
        group=SimpleNamespace(group_name='tp-group'),
        _lease=SimpleNamespace(_workspace=workspace), obj=object(),
        disabled=False, _pending_graph_inputs=[], _num_registered_rows=0)
    return scope, comm, workspace, epoch


class Graph63PushResourcesTests(unittest.TestCase):
    def test_preparation_owner_snapshot_expires_at_phase_end(self):
        from ember.bindings.owner_validation import owner_validation_batch
        from unittest.mock import patch
        import ember.research.graph63_push_resources as module
        scope, comm, workspace, epoch = setup()
        current, _ = current_graph63_push_resources(scope, comm,
            no_active_work=lambda: None, synchronize=lambda: None)
        with patch.object(module, '_snapshot', wraps=module._snapshot) as snapshot:
            with owner_validation_batch():
                current.owner.require_live(scope)
                first=snapshot.call_count
                current.owner.require_live(scope)
                self.assertEqual(snapshot.call_count, first)
            current.owner.require_live(scope)
            self.assertGreater(snapshot.call_count, first)
        workspace.data.push_slots[0].storage.base += 16
        with self.assertRaises(ValueError): current.owner.require_live(scope)

    def test_current_push_workspace_keeps_mutable_phase_storage(self):
        scope, comm, workspace, epoch = setup()
        calls = []
        current, receipt = current_graph63_push_resources(scope, comm,
            no_active_work=lambda: None, synchronize=lambda: calls.append('sync'))
        self.assertEqual(calls, ['sync'])
        self.assertEqual([p.address for p in current.push_slots],
                         [0x10000 + rank * 0x10000 for rank in range(4)])
        self.assertEqual(receipt.phase, 0)
        current.validate({'push'})
        epoch.phase = 1
        current.owner.require_live(scope)
        epoch.storage = Storage(0x90000, 8)
        with self.assertRaisesRegex(ValueError, 'storage changed'):
            current.owner.require_live(scope)

    def test_missing_finalize_or_closed_workspace_rejected(self):
        scope, comm, workspace, _ = setup()
        workspace._graph63_finalized = None
        with self.assertRaisesRegex(ValueError, 'post-barrier'):
            current_graph63_push_resources(scope, comm,
                no_active_work=lambda: None, synchronize=lambda: None)
        scope, comm, workspace, _ = setup()
        current, _ = current_graph63_push_resources(scope, comm,
            no_active_work=lambda: None, synchronize=lambda: None)
        workspace._symm_owner = None
        with self.assertRaisesRegex(ValueError, 'changed'):
            current.owner.require_live(scope)

    def test_pending_pull_registration_rejected_for_push_graph(self):
        scope, comm, _, _ = setup()
        comm._pending_graph_inputs.append((0x1000, 1024))
        with self.assertRaisesRegex(ValueError, 'changed'):
            current_graph63_push_resources(scope, comm,
                no_active_work=lambda: None, synchronize=lambda: None)


if __name__ == '__main__':
    unittest.main()
