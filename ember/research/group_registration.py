"""CPU gate for one fresh, four-rank TP4 communication registration.

This coordinates four *local descriptions*. It performs no transport, CUDA work,
native registration, synchronization, rollback, or communicator destruction.
The caller must make all ranks participate in the native collective after
``begin_native`` and must abort/destroy the whole generation on any failure.
"""

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope, require_text
from ember.bindings.collective_binding import (
    CollectiveRecipe, CommunicatorResources, PeerRegion, RegistrationInput,
    RegistrationReceipt,
)
from ember.resources.resource_manifest import ResourceCatalog


@dataclass(frozen=True)
class RankRegistration:
    scope: BindingScope
    recipes: tuple[CollectiveRecipe, ...]
    catalog: ResourceCatalog
    comm: CommunicatorResources
    # Provider attests that the device table was inspected/zeroed after this
    # communicator was created. registered_rows == 0 alone does not prove it.
    table_empty: bool


class GroupRegistration:
    """One-use preflight and explicit native-result gate; never calls a registrar.

    The expected identity must come from the current group coordinator. Local
    device/context and addresses may differ by rank. A closed or aborted gate
    cannot be retried; build a new communicator and generation instead.
    """

    def __init__(self, ranks, *, group, generation, compatibility):
        for name, value in (('group', group), ('generation', generation),
                            ('compatibility', compatibility)):
            require_text(value, name)
        self._ranks = tuple(ranks)
        self._expected = (group, generation, compatibility)
        self._state = 'new'
        self._inputs = None
        self._receipts = {}
        self._native_entered = False
        self._abort_reason = None

    @property
    def state(self):
        return self._state

    @property
    def ready(self):
        return self._state == 'ready'

    @property
    def abort_reason(self):
        return self._abort_reason

    def _inspect(self):
        if len(self._ranks) != 4:
            raise ValueError('TP4 requires exactly four rank descriptions')
        found = {}
        signatures = set()
        for entry in self._ranks:
            if not isinstance(entry, RankRegistration) or not isinstance(entry.scope, BindingScope):
                raise ValueError('invalid rank registration description')
            scope = entry.scope
            scope.validate()
            if (scope.world_size != 4 or
                    (scope.group, scope.generation, scope.compatibility) != self._expected or
                    scope.rank in found):
                raise ValueError('wrong, stale or duplicate TP4 group scope')
            if (not isinstance(entry.catalog, ResourceCatalog) or
                    not isinstance(entry.comm, CommunicatorResources)):
                raise ValueError('missing current resource or communicator provider')
            scope.require_same(entry.catalog.scope)
            scope.require_same(entry.comm.scope)
            entry.catalog.require_live(scope)
            if entry.table_empty is not True:
                raise ValueError('current communicator table is not attested empty')
            recipes = entry.recipes
            if not isinstance(recipes, tuple) or not recipes:
                raise ValueError('missing TP4 collective recipes')
            algorithms = set()
            pull_inputs = []
            signature = []
            seen_calls = set()
            for index, recipe in enumerate(recipes):
                if not isinstance(recipe, CollectiveRecipe):
                    raise ValueError('invalid collective recipe')
                recipe.validate()
                if recipe.sequence != index or recipe.call_id in seen_calls:
                    raise ValueError('duplicate or unordered collective call')
                seen_calls.add(recipe.call_id)
                algorithms.add(recipe.algorithm)
                signature.append((recipe.call_id, recipe.sequence, recipe.algorithm,
                                  recipe.row, recipe.nbytes))
                inp = entry.catalog.resolve(
                    recipe.input,
                    access='readwrite' if recipe.algorithm == 'pull' else 'read',
                )
                out = entry.catalog.resolve(recipe.output, access='write')
                if inp <= 0 or out <= 0 or inp % 16 or out % 16:
                    raise ValueError('invalid current collective address')
                if recipe.algorithm == 'pull':
                    if inp != out or recipe.row != len(pull_inputs):
                        raise ValueError('pull input/output or row order differs')
                    pull_inputs.append(RegistrationInput(
                        recipe.row, recipe.call_id, inp, recipe.nbytes))
                else:
                    if (recipe.nbytes > entry.comm.slot_bytes or
                            not (inp + recipe.nbytes <= out or out + recipe.nbytes <= inp)):
                        raise ValueError('push workspace capacity or alias violation')
            if 'pull' not in algorithms:
                raise ValueError('TP4 registration gate requires pull calls')
            entry.comm.validate(algorithms)
            if (entry.comm.table is None or len(pull_inputs) > entry.comm.table_rows):
                raise ValueError('pull table capacity exceeded')
            signatures.add(tuple(signature))
            found[scope.rank] = tuple(pull_inputs)
        if set(found) != set(range(4)) or len(signatures) != 1:
            raise ValueError('rank set or collective sequence differs')
        return found

    def preflight(self):
        if self._state != 'new':
            raise ValueError('group preflight is one-shot')
        try:
            self._inputs = self._inspect()
        except BaseException as error:
            self.abort(error)
            raise
        self._state = 'preflight'
        return self

    def begin_native(self):
        """Return current pending rows only after a complete second preflight.

        The caller supplies cross-process rendezvous and calls each rank's
        native registrar after graph capture exits. This method does neither.
        """
        if self._state != 'preflight':
            raise ValueError('native registration requires complete preflight')
        try:
            if self._inspect() != self._inputs:
                raise ValueError('current collective inputs changed after preflight')
        except BaseException as error:
            self.abort(error)
            raise
        self._native_entered = True
        self._state = 'registering'
        return dict(self._inputs)

    def record_native(self, rank, receipt):
        """Consume an explicit post-sync peer-table receipt from one rank."""
        if self._state != 'registering':
            raise ValueError('native receipt outside registration phase')
        try:
            if type(rank) is not int or rank not in self._inputs or rank in self._receipts:
                raise ValueError('unexpected or duplicate rank receipt')
            entry = next(e for e in self._ranks if e.scope.rank == rank)
            if not isinstance(receipt, RegistrationReceipt):
                raise ValueError('missing native registration receipt')
            entry.scope.require_same(receipt.scope)
            entry.comm.require_live()
            entry.catalog.require_live(entry.scope)
            if (receipt.completed is not True or receipt.visible is not True or
                    receipt.table_address != entry.comm.table.address or
                    not isinstance(receipt.rows, tuple) or
                    len(receipt.rows) != len(self._inputs[rank])):
                raise ValueError('incomplete or invisible native registration')
            for wanted, row in zip(self._inputs[rank], receipt.rows):
                if not isinstance(row, tuple) or len(row) != 4:
                    raise ValueError('incomplete peer table row')
                for peer_rank, region in enumerate(row):
                    if not isinstance(region, PeerRegion):
                        raise ValueError('missing peer mapping')
                    region.validate(peer_rank, wanted.nbytes, 16)
                if row[rank].address != wanted.address:
                    raise ValueError('native local pointer differs from current input')
        except BaseException as error:
            self.abort(error)
            raise
        self._receipts[rank] = receipt

    def commit_ready(self):
        if self._state != 'registering':
            raise ValueError('group is not registering')
        try:
            if set(self._receipts) != set(range(4)):
                raise ValueError('missing rank native receipt')
            if self._inspect() != self._inputs:
                raise ValueError('current collective inputs changed before Ready')
        except BaseException as error:
            self.abort(error)
            raise
        self._state = 'ready'
        return self

    def require_ready(self):
        if self._state != 'ready':
            raise ValueError('whole TP4 group is not Ready')
        try:
            if self._inspect() != self._inputs:
                raise ValueError('current collective inputs changed after Ready')
        except BaseException as error:
            self.abort(error)
            raise

    def abort(self, reason):
        if self._state == 'closed':
            raise ValueError('closed group cannot be aborted')
        self._state = 'aborted'
        self._abort_reason = str(reason)
        self._receipts.clear()

    def close(self, *, drained=False, graphs_destroyed=False, communicators_closed=False):
        """Invalidate the gate after caller-owned group-wide native cleanup.

        These booleans are caller attestations, not CPU synchronization or an
        automatic release. Partial native success is never reused.
        """
        if self._state == 'closed':
            return
        if self._native_entered and not (
            drained is True and graphs_destroyed is True and communicators_closed is True
        ):
            raise ValueError('native group requires drain, graph destroy and communicator close')
        self._state = 'closed'
        self._inputs = None
        self._receipts.clear()
