"""CPU coordination gate for graph 63's TP4 one-shot push sequence.

The fixed push kernel uses current peer slots and a local epoch; it does not
read the graph-input pull table. This gate coordinates four *descriptions* and
never calls CUDA, native registration, a barrier, or a graph backend. Provider
receipts remain attestations until checked by a real backend and model run.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

from ember.bindings.binding_identity import BindingScope, identity, require_hash, require_text
from ember.bindings.collective_binding import CollectiveBinding, PeerRegion


_PUSH = struct.Struct('<QQII6QI4x')
_CALLS = 129
_BYTES = 10240


@dataclass(frozen=True)
class PushWorkspaceReceipt:
    """Current communicator provider's post-finalize workspace attestation.

    ``zeroed`` records the initial slab initialization, while ``phase`` and
    ``quiescent`` describe the current epoch after any warmup/replay. A future
    native adapter must substantiate these claims; this class cannot inspect
    device memory or synchronize peers.
    """
    scope: BindingScope
    owner: object
    push_slots: tuple[PeerRegion, ...]
    epoch: PeerRegion
    slot_bytes: int
    push_mc: int
    phase: int
    finalized: bool
    zeroed: bool
    peer_visible: bool
    epoch_ready: bool
    quiescent: bool
    table_empty: bool
    pending_rows: int


@dataclass(frozen=True)
class PushRank:
    binding: CollectiveBinding
    workspace: PushWorkspaceReceipt


@dataclass(frozen=True)
class PushGraphReceipt:
    """One graph backend's completed local build, tagged by execution mode."""
    scope: BindingScope
    owner: object
    template_identity: str
    sequence_identity: str
    mode: str
    completed: bool


class PushGroupReady:
    """One-use TP4 push preflight and graph materialization receipt gate.

    The caller owns the rank bindings, catalogs, communicators and graph
    handles. ``close`` accepts cleanup attestations after any build attempt;
    it performs no cleanup itself. A failed gate is never retried in-place.
    """

    def __init__(self, ranks, *, group: str, generation: str,
                 compatibility: str, template_identity: str, mode: str):
        for label, value in (('group', group), ('generation', generation),
                             ('compatibility', compatibility)):
            require_text(value, label)
        require_hash(template_identity, 'shared graph template')
        if mode not in ('cpu-test', 'cuda'):
            raise ValueError('invalid push group execution mode')
        self._ranks = tuple(ranks)
        self._expected = (group, generation, compatibility)
        self._template_identity = template_identity
        self._mode = mode
        self._frozen_header = (self._expected, template_identity, mode)
        self.state = 'new'
        self.abort_reason = None
        self._packed = None
        self._sequence_identity = None
        self._graph_receipts = {}
        self._build_entered = False
        self._ever_aborted = False
        self._ever_closed = False
        self._source_refs = None
        self._recipe_fingerprints = None

    @property
    def template_identity(self):
        return self._template_identity

    @property
    def mode(self):
        return self._mode

    @property
    def ready(self):
        return self.state == 'ready'

    @property
    def sequence_identity(self):
        if self._sequence_identity is None:
            raise ValueError('push sequence is not preflighted')
        return self._sequence_identity

    def _inspect(self):
        if (self._expected, self.template_identity, self.mode) != self._frozen_header:
            raise ValueError('push group identity or mode changed')
        if len(self._ranks) != 4:
            raise ValueError('TP4 push requires exactly four rank descriptions')
        found = {}
        sources = {}
        fingerprints = {}
        signatures = set()
        phases = set()
        for entry in self._ranks:
            if not isinstance(entry, PushRank) or not isinstance(entry.binding, CollectiveBinding):
                raise ValueError('missing prepared push binding')
            binding = entry.binding
            comm = binding.comm
            scope = getattr(comm, 'scope', None)
            if not isinstance(scope, BindingScope):
                raise ValueError('missing current communicator scope')
            scope.validate()
            if (scope.world_size != 4 or scope.rank in found or
                    (scope.group, scope.generation, scope.compatibility) != self._expected):
                raise ValueError('wrong, stale or duplicate TP4 push rank')
            if (binding.ready is not True or binding.registrar is not None or
                    binding.registration_inputs != () or comm.registered_rows != 0):
                raise ValueError('push requires prepared local binding and empty graph table')
            binding.catalog.require_live(scope)
            comm.validate({'push'})
            receipt = entry.workspace
            if not isinstance(receipt, PushWorkspaceReceipt):
                raise ValueError('missing current push workspace receipt')
            scope.require_same(receipt.scope)
            if (receipt.owner is not comm.owner or
                    receipt.push_slots != comm.push_slots or
                    receipt.epoch != comm.epoch or
                    receipt.slot_bytes != comm.slot_bytes or
                    receipt.push_mc != comm.push_mc or
                    type(receipt.phase) is not int or not 0 <= receipt.phase < 2**64 or
                    any(value is not True for value in (
                        receipt.finalized, receipt.zeroed, receipt.peer_visible,
                        receipt.epoch_ready, receipt.quiescent, receipt.table_empty)) or
                    type(receipt.pending_rows) is not int or receipt.pending_rows != 0):
                raise ValueError('current push workspace/epoch is not ready')
            phases.add(receipt.phase)
            sources[scope.rank] = (binding, binding.catalog, comm, receipt, comm.owner)
            recipes = binding.recipes
            if not isinstance(recipes, tuple) or len(recipes) != _CALLS:
                raise ValueError('graph 63 requires 129 push calls')
            # CollectiveBinding exposes no prepared-recipe snapshot. pack()
            # reads its private _calls map, while recipes remains assignable.
            # Check exact object identity here to prevent a changed public
            # recipe from being validated against a stale packed call.
            prepared = getattr(binding, '_calls', None)
            if not isinstance(prepared, dict) or len(prepared) != _CALLS:
                raise ValueError('missing prepared push calls')
            fingerprints[scope.rank] = binding.sequence_identity
            signature = []
            blobs = []
            for index, recipe in enumerate(recipes):
                recipe.validate()
                if (recipe.sequence != index or recipe.algorithm != 'push' or
                        recipe.row is not None or recipe.nbytes != _BYTES or
                        prepared.get(recipe.call_id) is not recipe):
                    raise ValueError('unexpected graph 63 push call or size')
                signature.append((recipe.call_id, recipe.sequence, recipe.algorithm,
                                  recipe.row, recipe.nbytes))
                blob = binding.pack(recipe.call_id)
                if len(blob) != _PUSH.size:
                    raise ValueError('incorrect current push ABI size')
                inp, out, nvec, rank, *rest = _PUSH.unpack(blob)
                expected_in = binding.catalog.resolve(recipe.input, access='read')
                expected_out = binding.catalog.resolve(recipe.output, access='write')
                if (rank != scope.rank or nvec != _BYTES // 16 or
                        inp != expected_in or out != expected_out or
                        tuple(rest[:4]) != tuple(p.address for p in comm.push_slots) or
                        rest[4] != comm.epoch.address or rest[5] != comm.push_mc or
                        rest[6] != comm.slot_bytes or inp == out):
                    raise ValueError('packed push parameters differ from current resources')
                blobs.append(blob)
            signatures.add(tuple(signature))
            found[scope.rank] = tuple(blobs)
        if set(found) != set(range(4)) or len(signatures) != 1 or len(phases) != 1:
            raise ValueError('incomplete or inconsistent TP4 push sequence/epoch')
        if self._source_refs is not None and any(
                any(current is not previous for current, previous in
                    zip(sources[rank], self._source_refs[rank])) for rank in range(4)):
            raise ValueError('push binding, resource or workspace owner changed')
        if (self._recipe_fingerprints is not None and
                fingerprints != self._recipe_fingerprints):
            raise ValueError('push recipe or TensorView changed')
        if self._source_refs is None:
            self._source_refs = sources
            self._recipe_fingerprints = fingerprints
        return found, identity(next(iter(signatures)))

    def preflight(self):
        if self.state != 'new':
            raise ValueError('push group preflight is one-shot')
        try:
            self._packed, self._sequence_identity = self._inspect()
        except BaseException as error:
            self.abort(error)
            raise
        self.state = 'preflight'
        return self

    def begin_build(self):
        """Recheck all four current resources before graph backend work."""
        if self.state != 'preflight':
            raise ValueError('push graph build requires complete preflight')
        try:
            if self._inspect() != (self._packed, self._sequence_identity):
                raise ValueError('current push resources changed after preflight')
        except BaseException as error:
            self.abort(error)
            raise
        self._build_entered = True
        self.state = 'building'
        return dict(self._packed)

    def _require_lookup_state(self):
        if (not self._build_entered or self._ever_aborted or self._ever_closed or
                self.state not in ('building', 'ready')):
            raise ValueError('current push parameters require begun graph build')

    def _current_snapshot(self):
        """Validate the four-rank build snapshot and any committed graph owners."""
        current, sequence_identity = self._inspect()
        if (current != self._packed or
                sequence_identity != self._sequence_identity):
            raise ValueError('current push parameters changed after preflight')
        if self.state == 'ready':
            if set(self._graph_receipts) != set(range(4)):
                raise ValueError('missing rank graph materialization')
            for graph_rank, receipt in self._graph_receipts.items():
                self._source_refs[graph_rank][2].scope.require_same(receipt.scope)
                if (receipt.completed is not True or receipt.mode != self.mode or
                        receipt.template_identity != self.template_identity or
                        receipt.sequence_identity != self._sequence_identity):
                    raise ValueError('graph materialization changed after Ready')
                receipt.owner.require_live(receipt.scope)
        return current

    def current_scope(self, rank: int) -> BindingScope:
        """Return a validated rank scope without exposing binding internals."""
        self._require_lookup_state()
        try:
            if type(rank) is not int or rank not in range(4):
                raise ValueError('invalid push rank')
            self._current_snapshot()
            return self._source_refs[rank][2].scope
        except BaseException as error:
            self.abort(error)
            raise

    def current_packed(self, rank: int, sequence: int, call_id: str) -> bytes:
        """Return one fresh push ABI blob only while this group can build/use it.

        Revalidate all four ranks on every lookup. A caller cannot supply an
        old payload; any changed source, recipe, owner or epoch aborts the gate.
        """
        self._require_lookup_state()
        try:
            if (type(rank) is not int or rank not in range(4) or
                    type(sequence) is not int or not 0 <= sequence < _CALLS or
                    not isinstance(call_id, str)):
                raise ValueError('invalid push rank, sequence or call id')
            current = self._current_snapshot()
            binding = next(entry.binding for entry in self._ranks
                           if entry.binding.comm.scope.rank == rank)
            if binding.recipes[sequence].call_id != call_id:
                raise ValueError('push call id/sequence mismatch')
            return current[rank][sequence]
        except BaseException as error:
            self.abort(error)
            raise

    def _check_graph_receipt(self, rank, receipt):
        if type(rank) is not int or rank not in range(4) or rank in self._graph_receipts:
            raise ValueError('unexpected or duplicate graph receipt')
        if not isinstance(receipt, PushGraphReceipt):
            raise ValueError('missing graph materialization receipt')
        scope = next(e.binding.comm.scope for e in self._ranks if e.binding.comm.scope.rank == rank)
        scope.require_same(receipt.scope)
        if (receipt.completed is not True or receipt.mode != self.mode or
                receipt.template_identity != self.template_identity or
                receipt.sequence_identity != self._sequence_identity or
                receipt.owner is None or
                not callable(getattr(receipt.owner, 'require_live', None))):
            raise ValueError('incomplete or mismatched graph materialization')
        receipt.owner.require_live(scope)

    def record_materialized(self, rank, receipt):
        if self.state != 'building':
            raise ValueError('graph receipt outside push build phase')
        try:
            self._check_graph_receipt(rank, receipt)
            if self._inspect() != (self._packed, self._sequence_identity):
                raise ValueError('push resources changed during graph build')
        except BaseException as error:
            self.abort(error)
            raise
        self._graph_receipts[rank] = receipt

    def commit_ready(self):
        if self.state != 'building':
            raise ValueError('push group is not building')
        try:
            if set(self._graph_receipts) != set(range(4)):
                raise ValueError('missing rank graph materialization')
            if self._inspect() != (self._packed, self._sequence_identity):
                raise ValueError('push resources changed before Ready')
            for rank, receipt in self._graph_receipts.items():
                receipt.owner.require_live(receipt.scope)
        except BaseException as error:
            self.abort(error)
            raise
        self.state = 'ready'
        return dict(mode=self.mode, template=self.template_identity,
                    sequence=self._sequence_identity,
                    group=self._expected[0], generation=self._expected[1], ranks=(0, 1, 2, 3))

    def require_ready(self):
        if self.state != 'ready':
            raise ValueError('whole TP4 push group is not Ready')
        try:
            if self._inspect() != (self._packed, self._sequence_identity):
                raise ValueError('push resources changed after Ready')
            for receipt in self._graph_receipts.values():
                receipt.owner.require_live(receipt.scope)
        except BaseException as error:
            self.abort(error)
            raise

    def abort(self, reason):
        if self.state == 'closed':
            raise ValueError('closed push group cannot be aborted')
        self._ever_aborted = True
        self.state = 'aborted'
        self.abort_reason = str(reason)
        self._graph_receipts.clear()

    def close(self, *, drained=False, graphs_destroyed=False, communicators_closed=False):
        """Invalidate only after caller attests cleanup; never touches native state."""
        if self.state == 'closed':
            return
        if communicators_closed is not True:
            raise ValueError('push group requires communicator close')
        if self._build_entered and not (
                drained is True and graphs_destroyed is True and communicators_closed is True):
            raise ValueError('push group requires drain, graph destroy and communicator close')
        self.state = 'closed'
        self._ever_closed = True
        self._packed = None
        self._source_refs = None
        self._recipe_fingerprints = None
        self._graph_receipts.clear()
