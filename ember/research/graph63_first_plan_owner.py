"""One-shot Framework owner gate for graph-63's first FlashInfer plan.

This is an in-process preparation lease. The Framework must route every
structural writer through ``before_mutation`` and keep requests out of the
exclusive startup window. It is not a native graph/replay lifetime manager.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType

from ember.bindings.binding_identity import BindingScope


class Graph63FirstPlanLease:
    def __init__(self, manager, epoch):
        self._manager = manager
        self.scope = manager.scope
        self.epoch = epoch
        self.runner = manager.runner
        self.decode_owner = manager.decode_owner

    @property
    def live(self):
        return self._manager._lease is self and self._manager._live

    def require_current(self, scope, epoch):
        self._manager.assert_lease_current(self, scope, epoch)


class Graph63FirstPlanOwnerManager:
    """Hold stable startup owners during a single explicit plan/replan.

    ``no_active_work`` is a Framework callback checked under the same control
    lock used by structural mutators. It must return ``None`` on success and
    raise otherwise. The manager cannot make uninstrumented mutation safe.
    """

    def __init__(self, scope: BindingScope, runner, decode_owner, *,
                 workspace_receipt, no_active_work):
        if not isinstance(scope, BindingScope):
            raise ValueError('graph-63 scope required')
        scope.validate()
        if scope.world_size != 4 or scope.rank not in range(4):
            raise ValueError('graph-63 first plan requires TP4')
        if not callable(no_active_work):
            raise ValueError('Framework startup work gate required')
        self.scope = scope
        self.runner = runner
        self.decode_owner = decode_owner
        self.workspace_receipt = workspace_receipt
        self.no_active_work = no_active_work
        self._lock = RLock()
        self._epoch = 0
        self._lease = None
        self._live = False
        self._attempted = False
        self._snapshot = None
        self._config_snapshot = None
        self._workspace_snapshot = None
        self._serving_bridge = None

    def _owners(self):
        runner, decode = self.runner, self.decode_owner
        graph_runner = getattr(runner, 'decode_cuda_graph_runner', None)
        bridge = self._serving_bridge
        if (getattr(runner, 'graph63_static_decode_runner', None) is not decode
                or (graph_runner is not None and (
                    graph_runner is not bridge
                    or getattr(bridge, 'static', None) is not decode
                    or getattr(bridge, '_closed', True)))
                or getattr(decode, 'graph63_static_prepared', None) is not True
                or getattr(decode, 'graph63_capture_complete', None) is not False):
            raise ValueError('graph-63 static owner is not current')
        backend = getattr(decode, 'attn_backend', None)
        values = (
            getattr(runner, 'model', None),
            getattr(runner, 'model_config', None),
            getattr(runner, 'token_to_kv_pool', None),
            getattr(runner, 'req_to_token_pool', None),
            getattr(runner, 'graph_shared_output', None),
            getattr(decode, 'buffers', None),
            getattr(decode, 'buffer_registry', None),
            backend,
        )
        if any(value is None for value in values):
            raise ValueError('graph-63 static resource is missing')
        return values

    def _config(self):
        config = self.runner.model_config
        hf = getattr(config, 'hf_config', None)
        return (getattr(hf, 'model_type', None),
                getattr(hf, 'num_hidden_layers', None),
                getattr(config, 'hidden_size', None),
                getattr(config, 'vocab_size', None),
                str(getattr(config, 'dtype', None)),
                getattr(self.decode_owner.attn_backend, 'num_wrappers', None))

    def _workspace(self):
        receipt = self.workspace_receipt
        backend = self._owners()[-1]
        tensor = getattr(backend, 'workspace_buffer', None)
        if not isinstance(receipt, dict) or receipt is not getattr(
                backend, 'graph63_workspace_zero_receipt', None):
            raise ValueError('missing graph-63 first-use workspace receipt')
        if tensor is None or receipt.get('tensor') is not tensor:
            raise ValueError('graph-63 workspace owner changed')
        storage = tensor.untyped_storage()
        event = receipt.get('completion_event')
        if (receipt.get('storage_token') != storage._cdata
                or receipt.get('data_ptr') != tensor.data_ptr()
                or receipt.get('nbytes') != storage.nbytes()
                or receipt.get('device') != str(tensor.device)
                or not callable(getattr(event, 'query', None))
                or event.query() is not True):
            raise ValueError('graph-63 zeroed workspace changed or is incomplete')
        return (tensor, storage._cdata, tensor.data_ptr(), storage.nbytes(),
                str(tensor.device), event)

    def _check(self, lease, scope, epoch):
        if lease is not self._lease or not self._live or epoch != self._epoch:
            raise ValueError('graph-63 first-plan lease expired')
        self.scope.require_same(scope)
        if self.no_active_work() is not None:
            raise ValueError('Framework work gate returned a nonempty receipt')
        current = self._owners()
        if any(left is not right for left, right in zip(current, self._snapshot)):
            raise ValueError('graph-63 static owner changed')
        if self._config() != self._config_snapshot:
            raise ValueError('graph-63 model/attention configuration changed')
        workspace = self._workspace()
        original = self._workspace_snapshot
        if (workspace[0] is not original[0] or workspace[1:5] != original[1:5]
                or workspace[5] is not original[5]):
            raise ValueError('graph-63 workspace changed after owner acquisition')

    def acquire_static(self):
        with self._lock:
            if self._lease is not None:
                raise ValueError('graph-63 first-plan lease is one-shot')
            if self.no_active_work() is not None:
                raise ValueError('Framework work gate returned a nonempty receipt')
            snapshot = self._owners()
            workspace = self._workspace()
            if self._config() != ('qwen3', 64, 5120, 151936,
                                   'torch.bfloat16', 1):
                raise ValueError('unsupported graph-63 model/attention configuration')
            self._epoch += 1
            self._snapshot = snapshot
            self._config_snapshot = self._config()
            self._workspace_snapshot = workspace
            self._live = True
            self._lease = Graph63FirstPlanLease(self, self._epoch)
            return self._lease

    def assert_lease_current(self, lease, scope, epoch):
        with self._lock:
            self._check(lease, scope, epoch)

    @contextmanager
    def exclusive_first_plan(self, lease, workspace_receipt, static_runner):
        with self._lock:
            if self._attempted:
                raise ValueError('graph-63 first plan already attempted')
            if workspace_receipt is not self.workspace_receipt or static_runner is not self.decode_owner:
                raise ValueError('graph-63 first-plan owner/receipt mismatch')
            self._check(lease, lease.scope, lease.epoch)
            self._attempted = True
            try:
                yield
                self._check(lease, lease.scope, lease.epoch)
            except BaseException:
                self._live = False
                raise

    def assert_first_plan_current(self, lease, workspace_receipt, static_runner):
        with self._lock:
            if not self._attempted or workspace_receipt is not self.workspace_receipt or static_runner is not self.decode_owner:
                raise ValueError('graph-63 first plan is not in its owner window')
            self._check(lease, lease.scope, lease.epoch)

    def before_mutation(self, operation):
        """Call before every structural writer; a writer must hold this lock."""
        with self._lock:
            if self._live:
                raise ValueError(f'graph-63 owner is pinned: {operation}')

    def register_serving_bridge(self, bridge):
        """Allow this exact disposable bridge to replace the startup graph slot."""
        with self._lock:
            if self._serving_bridge is not None:
                raise ValueError('graph-63 serving bridge already registered')
            self._check(self._lease, self.scope, self._epoch)
            if (getattr(bridge, 'model_runner', None) is not self.runner
                    or getattr(bridge, 'static', None) is not self.decode_owner
                    or getattr(bridge, '_closed', True)):
                raise ValueError('graph-63 serving bridge owner mismatch')
            self._serving_bridge = bridge

    def close(self):
        """Invalidates preparation; native graph lifetime needs a separate gate."""
        with self._lock:
            self._live = False


@dataclass(frozen=True)
class ProbedGraph63FirstPlan:
    """A held diagnostic plan receipt, never a native graph Ready token."""
    manager: Graph63FirstPlanOwnerManager
    lease: Graph63FirstPlanLease
    workspace_receipt: dict
    probe: Mapping

    def require_live(self):
        self.lease.require_current(self.lease.scope, self.lease.epoch)
        if (self.probe.get('kind') != 'graph63-first-plan-probe'
                or self.probe.get('graph_ready') is not False
                or self.probe.get('rank_scope') != self.lease.scope
                or self.probe.get('owner_epoch') != self.lease.epoch
                or not callable(getattr(self.probe.get('completion_event'), 'query', None))
                or self.probe['completion_event'].query() is not True):
            raise ValueError('graph-63 diagnostic plan receipt changed')

    def close(self):
        self.manager.close()


def probe_graph63_first_plan(scope: BindingScope, runner, decode_owner, *,
                             no_active_work) -> ProbedGraph63FirstPlan:
    """Call the fixed fork's real first-plan path under a one-shot owner gate.

    The Framework must supply a synchronous startup work gate and arrange all
    structural mutators to call ``manager.before_mutation``. This function
    does not publish graph readiness or install a serving path.
    """
    backend = getattr(decode_owner, 'attn_backend', None)
    receipt = getattr(backend, 'graph63_workspace_zero_receipt', None)
    manager = Graph63FirstPlanOwnerManager(scope, runner, decode_owner,
        workspace_receipt=receipt, no_active_work=no_active_work)
    lease = manager.acquire_static()
    if getattr(runner, 'graph63_owner_manager', None) is not None:
        manager.close()
        raise ValueError('graph-63 owner manager is already attached')
    runner.graph63_owner_manager = manager
    try:
        probe = decode_owner.probe_graph63_first_decode_plan(
            owner_lease=lease, workspace_receipt=receipt)
        if not isinstance(probe, dict):
            raise ValueError('graph-63 first plan returned no diagnostic receipt')
        held = ProbedGraph63FirstPlan(manager, lease, receipt,
                                     MappingProxyType(dict(probe)))
        held.require_live()
        return held
    except BaseException:
        manager.close()
        if getattr(runner, 'graph63_owner_manager', None) is manager:
            runner.graph63_owner_manager = None
        raise
