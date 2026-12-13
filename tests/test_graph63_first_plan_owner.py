import unittest
from types import SimpleNamespace

from ember.research.graph63_first_plan_owner import (
    Graph63FirstPlanOwnerManager, probe_graph63_first_plan,
)
from ember.research.graph63_framework_resources import build_graph63_framework_resources
from tests.test_graph63_framework_resources import fixture, scope


class Workspace:
    def __init__(self):
        self.storage = SimpleNamespace(_cdata=17, nbytes=lambda: 4096)
        self.device = 'cpu'

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return 0x8000


class Event:
    def __init__(self):
        self.done = True

    def query(self):
        return self.done


def setup():
    names, runner, decode, _ = fixture()
    workspace, event = Workspace(), Event()
    receipt = dict(tensor=workspace, storage_token=17, data_ptr=0x8000,
                   nbytes=4096, device='cpu', completion_event=event)
    backend = SimpleNamespace(workspace_buffer=workspace,
                              graph63_workspace_zero_receipt=receipt,
                              num_wrappers=1)
    decode.attn_backend = backend
    decode.buffer_registry = object()
    decode.graph63_static_prepared = True
    decode.graph63_capture_complete = False
    runner.graph63_static_decode_runner = decode
    runner.decode_cuda_graph_runner = None
    active = {'value': False}

    def no_active_work():
        if active['value']:
            raise ValueError('active work')

    manager = Graph63FirstPlanOwnerManager(scope(), runner, decode,
        workspace_receipt=receipt, no_active_work=no_active_work)
    return manager, runner, decode, receipt, event, active, names


def replace_workspace_and_rewrite_receipt(values):
    workspace = Workspace()
    values[2].attn_backend.workspace_buffer = workspace
    values[3]['tensor'] = workspace


class Graph63FirstPlanOwnerTests(unittest.TestCase):
    def test_registered_serving_bridge_keeps_exact_static_owner(self):
        manager, runner, decode, _, _, _, _ = setup()
        lease = manager.acquire_static()
        bridge = SimpleNamespace(model_runner=runner, static=decode, _closed=False)
        manager.register_serving_bridge(bridge)
        runner.decode_cuda_graph_runner = bridge
        lease.require_current(scope(), lease.epoch)
        with self.assertRaisesRegex(ValueError, 'already registered'):
            manager.register_serving_bridge(bridge)
        runner.decode_cuda_graph_runner = object()
        with self.assertRaisesRegex(ValueError, 'static owner'):
            lease.require_current(scope(), lease.epoch)
        runner.decode_cuda_graph_runner = bridge
        bridge._closed = True
        with self.assertRaisesRegex(ValueError, 'static owner'):
            lease.require_current(scope(), lease.epoch)
        manager.close()

    def test_entry_calls_first_plan_and_holds_diagnostic_receipt(self):
        manager, runner, decode, receipt, event, _, names = setup()
        # The entry creates its own manager. The fake method exercises the
        # same manager calls as the fixed fork's CPU-tested plan probe.
        def plan(*, owner_lease, workspace_receipt):
            current = runner.graph63_owner_manager
            with current.exclusive_first_plan(owner_lease, workspace_receipt,
                                              decode):
                current.assert_first_plan_current(owner_lease,
                                                  workspace_receipt, decode)
            return dict(kind='graph63-first-plan-probe', graph_ready=False,
                        rank_scope=owner_lease.scope, owner_epoch=owner_lease.epoch,
                        completion_event=event)

        decode.probe_graph63_first_decode_plan = plan
        held = probe_graph63_first_plan(scope(), runner, decode,
                                       no_active_work=manager.no_active_work)
        held.require_live()
        self.assertIs(runner.graph63_owner_manager, held.manager)
        resources = build_graph63_framework_resources(scope(), runner=runner,
            decode_owner=decode, pin=held.lease, weight_names=names,
            device='cpu')
        resources.require_live(scope())
        resources.close()
        held.close()
        with self.assertRaisesRegex(ValueError, 'expired'):
            held.require_live()

    def test_entry_failure_invalidates_owner(self):
        manager, runner, decode, _, _, _, _ = setup()
        def failed_plan(**_):
            raise RuntimeError('plan failure')
        decode.probe_graph63_first_decode_plan = failed_plan
        with self.assertRaisesRegex(RuntimeError, 'plan failure'):
            probe_graph63_first_plan(scope(), runner, decode,
                                     no_active_work=manager.no_active_work)
        self.assertIsNone(runner.graph63_owner_manager)

    def test_exclusive_plan_and_mutation_gate(self):
        manager, _, decode, receipt, _, _, _ = setup()
        lease = manager.acquire_static()
        lease.require_current(scope(), lease.epoch)
        with self.assertRaisesRegex(ValueError, 'pinned'):
            manager.before_mutation('weight update')
        with manager.exclusive_first_plan(lease, receipt, decode):
            self.assertIsNone(manager.assert_first_plan_current(lease, receipt, decode))
            with self.assertRaisesRegex(ValueError, 'pinned'):
                manager.before_mutation('pool replacement')
        with self.assertRaisesRegex(ValueError, 'already attempted'):
            with manager.exclusive_first_plan(lease, receipt, decode):
                pass
        manager.close()
        with self.assertRaisesRegex(ValueError, 'expired'):
            lease.require_current(scope(), lease.epoch)
        manager.before_mutation('weight update')

    def test_owner_workspace_and_pending_work_fail(self):
        for change in (
            lambda x: setattr(x[1], 'model', object()),
            lambda x: setattr(x[2], 'buffers', object()),
            lambda x: setattr(x[2].attn_backend.workspace_buffer.storage,
                              '_cdata', 18),
            lambda x: setattr(x[4], 'done', False),
            lambda x: x[5].update(value=True),
            replace_workspace_and_rewrite_receipt,
        ):
            with self.subTest(change=change):
                values = setup()
                manager = values[0]
                lease = manager.acquire_static()
                change(values)
                with self.assertRaises(ValueError):
                    lease.require_current(scope(), lease.epoch)
                manager.close()

    def test_failed_plan_poisoned_and_wrong_receipt_rejected(self):
        manager, _, decode, receipt, _, _, _ = setup()
        lease = manager.acquire_static()
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            with manager.exclusive_first_plan(lease, dict(receipt), decode):
                pass
        with self.assertRaisesRegex(RuntimeError, 'plan failed'):
            with manager.exclusive_first_plan(lease, receipt, decode):
                raise RuntimeError('plan failed')
        with self.assertRaisesRegex(ValueError, 'expired'):
            lease.require_current(scope(), lease.epoch)


if __name__ == '__main__':
    unittest.main()
