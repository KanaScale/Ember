"""Current graph-63 push workspace from the fixed SGLang communicator.

The fork records a finalize receipt only after local zero completion and the
peer barrier. This adapter reads current mapped tensors and phase under a
Framework no-work gate; graph-63 push does not register pull table rows.
"""
from __future__ import annotations

from ember.bindings.binding_identity import BindingScope
from ember.bindings.owner_validation import shared_owner_check
from ember.bindings.collective_binding import (
    COMMUNICATOR_SOURCE_SHA256, CommunicatorResources, PeerRegion,
)
from ember.bindings.current_tensor_resources import TensorSource, _snapshot
from .push_group_ready import PushWorkspaceReceipt


class Graph63PushOwner:
    def __init__(self, scope, ca_comm, workspace, proof, no_active_work, allow_registered_pull=False):
        self.allow_registered_pull = allow_registered_pull
        self.scope = scope
        self.ca_comm = ca_comm
        self.workspace = workspace
        self.proof = proof
        self.no_active_work = no_active_work
        self._comm_obj = ca_comm.__dict__['obj']
        self._slots = tuple(workspace.data.push_slots)
        self._epoch = workspace.control.epoch
        device = f'cuda:{scope.device}'
        self._snapshots = tuple(_snapshot(TensorSource(
            f'push.peer.{rank}', lambda t=tensor: t), device)
            for rank, tensor in enumerate(self._slots))
        self._epoch_snapshot = _snapshot(
            TensorSource('push.epoch', lambda: self._epoch), device)
        self._phase = int(self._epoch.item())

    @shared_owner_check
    def require_live(self, scope):
        self.scope.require_same(scope)
        if self.no_active_work() is not None:
            raise ValueError('Framework push work gate returned a nonempty receipt')
        comm, workspace = self.ca_comm, self.workspace
        if (getattr(comm, 'disabled', None) is not False
                or getattr(comm, '_lease', None) is None
                or getattr(comm._lease, '_workspace', None) is not workspace
                or comm.__dict__.get('obj') is not self._comm_obj
                or getattr(workspace, '_symm_owner', None) is None
                or getattr(workspace, '_graph63_finalized', None) is not self.proof
                or any(left is not right for left, right in zip(self.proof,
                    (workspace._symm_owner, workspace._data,
                     workspace._control, workspace._capacity)))
                or len(workspace.data.push_slots) != len(self._slots)
                or any(left is not right for left, right in zip(
                    workspace.data.push_slots, self._slots))
                or workspace.control.epoch is not self._epoch
                or getattr(comm, '_pending_graph_inputs', None) != []
                or (not self.allow_registered_pull and getattr(comm, '_num_registered_rows', None) != 0)):
            raise ValueError('current graph-63 push communicator changed')
        device = f'cuda:{scope.device}'
        for rank, tensor in enumerate(self._slots):
            if _snapshot(TensorSource(f'push.peer.{rank}', lambda t=tensor: t),
                         device) != self._snapshots[rank]:
                raise ValueError('current graph-63 push peer mapping changed')
        if _snapshot(TensorSource('push.epoch', lambda: self._epoch),
                     device) != self._epoch_snapshot:
            raise ValueError('current graph-63 push epoch storage changed')
        # The push kernel reads this stable epoch storage and commits a new
        # phase on every replay. Only its storage identity is invariant.


def current_graph63_push_resources(scope: BindingScope, ca_comm, *,
                                   no_active_work, synchronize=None, allow_registered_pull=False):
    """Return live communicator and workspace receipts for this rank.

    The caller must invoke this after all four ranks finalized their symmetric
    workspace and before any graph build. ``no_active_work`` excludes request
    traffic and structural writes. The default synchronizes the local CUDA
    device before reading the current phase; tests inject a CPU sync callback.
    """
    if not isinstance(scope, BindingScope) or not callable(no_active_work):
        raise ValueError('current push scope/work gate required')
    scope.validate()
    if (scope.world_size != 4 or scope.rank not in range(4)
            or getattr(ca_comm, 'rank', None) != scope.rank
            or getattr(ca_comm, 'world_size', None) != 4
            or getattr(getattr(ca_comm, 'group', None), 'group_name', None) != scope.group
            or 'obj' not in getattr(ca_comm, '__dict__', {})):
        raise ValueError('graph-63 push communicator not finalized for rank')
    if no_active_work() is not None:
        raise ValueError('Framework push work gate returned a nonempty receipt')
    workspace = getattr(getattr(ca_comm, '_lease', None), '_workspace', None)
    proof = getattr(workspace, '_graph63_finalized', None)
    if (not isinstance(proof, tuple) or len(proof) != 4
            or proof[0] is None or proof[0] is not workspace._symm_owner
            or proof[1] is not workspace._data or proof[2] is not workspace._control
            or proof[3] is not workspace._capacity):
        raise ValueError('no current post-barrier graph-63 workspace proof')
    if synchronize is None:
        import torch
        synchronize = lambda: torch.cuda.synchronize(scope.device)
    if not callable(synchronize):
        raise ValueError('current push synchronizer required')
    synchronize()
    owner = Graph63PushOwner(scope, ca_comm, workspace, proof, no_active_work, allow_registered_pull)
    owner.require_live(scope)
    capacity = workspace.capacity
    slots = owner._slots
    if (type(capacity.push_slot_bytes) is not int
            or capacity.push_slot_bytes <= 0 or len(slots) != 4):
        raise ValueError('incomplete graph-63 push slots')
    for tensor in slots:
        if (str(tensor.dtype) != 'torch.uint8'
                or tuple(tensor.shape) != (8, capacity.push_slot_bytes)):
            raise ValueError('wrong graph-63 push slot layout')
    epoch = owner._epoch
    if str(epoch.dtype) != 'torch.int64' or tuple(epoch.shape) != (1,):
        raise ValueError('wrong graph-63 push epoch layout')
    phase = owner._phase
    if not 0 <= phase < 2**64:
        raise ValueError('wrong graph-63 push phase')
    regions = tuple(PeerRegion(rank, tensor.data_ptr(),
                    tensor.numel() * tensor.element_size())
                    for rank, tensor in enumerate(slots))
    epoch_region = PeerRegion(scope.rank, epoch.data_ptr(),
                              epoch.numel() * epoch.element_size())
    communicator = CommunicatorResources(
        scope, COMMUNICATOR_SOURCE_SHA256, owner, True,
        push_slots=regions, epoch=epoch_region,
        slot_bytes=capacity.push_slot_bytes,
        push_mc=workspace.data.push_mc or 0,
        registered_rows=0,
    )
    communicator.validate({'push'})
    workspace_receipt = PushWorkspaceReceipt(
        scope, owner, regions, epoch_region, capacity.push_slot_bytes,
        workspace.data.push_mc or 0, phase, True, True, True, True,
        True, True, 0,
    )
    owner.require_live(scope)
    return communicator, workspace_receipt
