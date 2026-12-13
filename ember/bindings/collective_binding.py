"""CPU contracts for the pinned SGLang BF16 TP4 push and graph-table pull ABI.

Addresses come from current providers, never capture observations. This module
does not open IPC handles, synchronize CUDA, or certify a provider's claims.
The registrar must finish native registration and visibility before returning.
"""
from dataclasses import asdict, dataclass
import math
import struct

from .binding_identity import BindingScope, identity, require_text
from .gemm_calls import TensorView


# custom_all_reduce_v2.py at b8eab207d843333be3a5a6739678dd59fe47e89a.
COMMUNICATOR_SOURCE_SHA256 = '0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6'
PUSH_SYMBOL = ('_ZN6sglang28all_reduce_1shot_push_kernelI13__nv_bfloat16Lj4ELb1EEE'
               'vNS_19AllReducePushParamsIXT0_EEE')
PULL_SYMBOL = ('_ZN6sglang28all_reduce_2shot_pull_kernelINS_13LoadStoreImplINS_6device'
               '13AlignedVectorI14__nv_bfloat162Lm4EEELj4ELb1EEE13__nv_bfloat16Lj4ELb1EEE'
               'vNS_19AllReducePullParamsIXT1_EEE')


def _integer(value, name, minimum=0, maximum=2**64-1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'invalid {name}')


def _pointer(value, name, alignment=16, nullable=False):
    _integer(value, name, 0 if nullable else 1)
    if value % alignment:
        raise ValueError(f'misaligned {name}')


@dataclass(frozen=True)
class PeerRegion:
    """One current communicator-owned mapping in this process's VA space."""
    rank: int
    address: int
    nbytes: int

    def validate(self, rank, minimum, alignment):
        _integer(self.rank, 'region owner', 0, 3)
        if self.rank != rank:
            raise ValueError('wrong peer region owner/order')
        _pointer(self.address, 'region address', alignment)
        _integer(self.nbytes, 'region extent', minimum)
        if self.address + self.nbytes > 2**64:
            raise ValueError('region address overflow')


@dataclass(frozen=True)
class CollectiveRecipe:
    call_id: str
    sequence: int
    algorithm: str
    input: TensorView
    output: TensorView
    nbytes: int
    row: int | None = None

    def validate(self):
        require_text(self.call_id, 'collective call id')
        _integer(self.sequence, 'collective sequence')
        if self.algorithm not in ('push', 'pull'):
            raise ValueError('unsupported collective algorithm')
        _integer(self.nbytes, 'collective size', 16, (2**32-1)*2)
        if self.nbytes % 16:
            raise ValueError('collective size must be vector aligned')
        for view in (self.input, self.output):
            if not isinstance(view, TensorView):
                raise ValueError('collective operands must be tensor views')
            view.validate()
            expected = 1
            for size, stride in reversed(tuple(zip(view.shape, view.stride))):
                if size > 1 and stride != expected:
                    raise ValueError('collective operand is not contiguous')
                expected *= size
            if view.dtype != 'bfloat16' or math.prod(view.shape)*2 != self.nbytes:
                raise ValueError('collective dtype/extent mismatch')
        if self.algorithm == 'push':
            if self.row is not None:
                raise ValueError('push cannot depend on a graph table row')
        else:
            _integer(self.row, 'pull row', 0, 2**32-1)

    @property
    def symbol(self):
        self.validate()
        return PUSH_SYMBOL if self.algorithm == 'push' else PULL_SYMBOL


@dataclass(frozen=True)
class CommunicatorResources:
    scope: BindingScope
    source_sha256: str
    owner: object
    initialized: bool
    push_slots: tuple[PeerRegion, ...] = ()
    epoch: PeerRegion | None = None
    slot_bytes: int = 0
    table: PeerRegion | None = None
    table_rows: int = 0
    semaphores: tuple[PeerRegion, ...] = ()
    pull_buffers: tuple[PeerRegion, ...] = ()
    push_mc: int = 0
    semaphore_mc: int = 0
    pull_mc: int = 0
    pull_blocks: int = 1
    registered_rows: int = 0

    def require_live(self):
        self.scope.validate()
        if self.scope.world_size != 4 or self.source_sha256 != COMMUNICATOR_SOURCE_SHA256:
            raise ValueError('unsupported communicator topology/source identity')
        if self.initialized is not True or not callable(getattr(self.owner, 'require_live', None)):
            raise ValueError('communicator has no initialized live owner')
        self.owner.require_live(self.scope)

    def validate(self, algorithms):
        self.require_live()
        if not algorithms or set(algorithms) - {'push', 'pull'}:
            raise ValueError('unsupported communicator use')
        def peers(regions, size, alignment):
            if not isinstance(regions, tuple) or len(regions) != 4:
                raise ValueError('incomplete peer workspace')
            for rank, region in enumerate(regions):
                if not isinstance(region, PeerRegion):
                    raise ValueError('invalid peer mapping')
                region.validate(rank, size, alignment)
        if 'push' in algorithms:
            _integer(self.slot_bytes, 'push slot stride', 16, (2**32-1)//8)
            if self.slot_bytes % 16:
                raise ValueError('push slot stride is not vector aligned')
            peers(self.push_slots, self.slot_bytes*8, 16)
            if not isinstance(self.epoch, PeerRegion):
                raise ValueError('missing push epoch resource')
            self.epoch.validate(self.scope.rank, 8, 8)
            _pointer(self.push_mc, 'push multicast address', nullable=True)
        if 'pull' in algorithms:
            if type(self.registered_rows) is not int or self.registered_rows != 0:
                raise ValueError('registration requires a fresh communicator table')
            _integer(self.table_rows, 'table rows', 1, 131072)
            _integer(self.pull_blocks, 'pull blocks', 1, 2**32-1)
            if not isinstance(self.table, PeerRegion):
                raise ValueError('missing current peer table')
            self.table.validate(self.scope.rank, self.table_rows*32, 8)
            peers(self.semaphores, self.pull_blocks*128, 128)
            peers(self.pull_buffers, 1, 16)
            _pointer(self.semaphore_mc, 'semaphore multicast address', 128, True)
            _pointer(self.pull_mc, 'pull multicast address', nullable=True)


@dataclass(frozen=True)
class RegistrationInput:
    row: int
    call_id: str
    address: int
    nbytes: int


@dataclass(frozen=True)
class RegistrationReceipt:
    scope: BindingScope
    table_address: int
    rows: tuple[tuple[PeerRegion, ...], ...]
    completed: bool
    visible: bool


class CollectiveBinding:
    """One fresh registration transaction; caller owns catalog and communicator.

    Registrar protocol: register(comm, inputs) -> RegistrationReceipt;
    rollback(comm) must undo even a partially failed register; unregister(comm,
    receipt) releases this transaction only. Native collective participation and
    synchronization are provider responsibilities. close(drained=True) is the
    caller's explicit assertion that no graph is using the registrations.
    """
    def __init__(self, recipes, catalog, comm, registrar=None):
        self.recipes = tuple(recipes)
        self.catalog = catalog
        self.comm = comm
        self.registrar = registrar
        self._state = 'new'
        self._receipt = None
        self._rollback_pending = False
        self.registration_inputs = ()
        self._calls = {}

    @property
    def sequence_identity(self):
        return identity([asdict(recipe) for recipe in self.recipes])

    @property
    def ready(self):
        return self._state == 'ready'

    def _addresses(self, recipe):
        self.catalog.require_live(self.comm.scope)
        inp = self.catalog.resolve(recipe.input, access='readwrite' if recipe.algorithm == 'pull' else 'read')
        out = self.catalog.resolve(recipe.output, access='write')
        _pointer(inp, 'collective input')
        _pointer(out, 'collective output')
        if recipe.algorithm == 'pull' and inp != out:
            raise ValueError('graph-table two-shot pull requires in-place input/output')
        if recipe.algorithm == 'push':
            if not (inp + recipe.nbytes <= out or out + recipe.nbytes <= inp):
                raise ValueError('qualified push requires disjoint input/output')
            if recipe.nbytes > self.comm.slot_bytes:
                raise ValueError('input exceeds push slot capacity')
        return inp, out

    def prepare(self):
        if self._state != 'new':
            raise ValueError('collective binding is not fresh')
        attempted = False
        try:
            if not self.recipes or any(not isinstance(r, CollectiveRecipe) for r in self.recipes):
                raise ValueError('missing collective recipes')
            for index, recipe in enumerate(self.recipes):
                recipe.validate()
                if recipe.sequence != index or recipe.call_id in self._calls:
                    raise ValueError('duplicate or noncontiguous collective sequence')
                self._calls[recipe.call_id] = recipe
            self.comm.validate({r.algorithm for r in self.recipes})
            entries = []
            for recipe in self.recipes:
                inp, _ = self._addresses(recipe)
                if recipe.algorithm == 'pull':
                    if recipe.row != len(entries) or recipe.row >= self.comm.table_rows:
                        raise ValueError('noncontiguous or overflowing pull table row')
                    entries.append(RegistrationInput(recipe.row, recipe.call_id, inp, recipe.nbytes))
            self.registration_inputs = tuple(entries)
            if entries:
                if any(not callable(getattr(self.registrar, name, None))
                       for name in ('register', 'rollback', 'unregister')):
                    raise ValueError('pull requires transactional registrar')
                attempted = True
                self._rollback_pending = True
                receipt = self.registrar.register(self.comm, self.registration_inputs)
                self._validate_receipt(receipt)
                self._receipt = receipt
            self.comm.require_live()
            self.catalog.require_live(self.comm.scope)
            self._rollback_pending = False
            self._state = 'ready'
            return self
        except BaseException as error:
            self._state = 'failed'
            if attempted:
                try:
                    self.registrar.rollback(self.comm)
                    self._receipt = None
                    self._rollback_pending = False
                except BaseException as cleanup:
                    raise BaseExceptionGroup('registration failed and rollback failed', [error, cleanup])
            raise

    def _validate_receipt(self, receipt):
        if not isinstance(receipt, RegistrationReceipt):
            raise ValueError('missing registration receipt')
        self.comm.scope.require_same(receipt.scope)
        if (receipt.completed is not True or receipt.visible is not True
                or receipt.table_address != self.comm.table.address
                or not isinstance(receipt.rows, tuple)
                or len(receipt.rows) != len(self.registration_inputs)):
            raise ValueError('incomplete or invisible registration')
        for entry, row in zip(self.registration_inputs, receipt.rows):
            if not isinstance(row, tuple) or len(row) != 4:
                raise ValueError('incomplete peer table row')
            for rank, region in enumerate(row):
                if not isinstance(region, PeerRegion):
                    raise ValueError('invalid registered peer mapping')
                region.validate(rank, entry.nbytes, 16)
            if row[self.comm.scope.rank].address != entry.address:
                raise ValueError('registered local input does not match current resource')

    def pack(self, call_id):
        if self._state != 'ready':
            raise ValueError('collective binding is not registered/ready')
        self.comm.require_live()
        if call_id not in self._calls:
            raise ValueError('unknown collective call')
        recipe = self._calls[call_id]
        inp, out = self._addresses(recipe)
        if recipe.algorithm == 'push':
            return struct.pack('<QQII6QI4x', inp, out, recipe.nbytes//16, self.comm.scope.rank,
                *(r.address for r in self.comm.push_slots), self.comm.epoch.address,
                self.comm.push_mc, self.comm.slot_bytes)
        self._validate_receipt(self._receipt)
        if self.registration_inputs[recipe.row].address != inp:
            raise ValueError('registered input was replaced')
        return struct.pack('<QIIQ10Q', out, recipe.nbytes//16, self.comm.scope.rank,
            self.comm.table.address + recipe.row*32, *(r.address for r in self.comm.semaphores),
            *(r.address for r in self.comm.pull_buffers), self.comm.semaphore_mc, self.comm.pull_mc)

    def close(self, *, drained=False):
        if self._state == 'closed':
            return
        if self._state == 'ready' and drained is not True:
            raise ValueError('caller must drain graph execution before unregister')
        self._state = 'failed'  # No packing if native unregister throws.
        if self._rollback_pending:
            self.registrar.rollback(self.comm)
            self._rollback_pending = False
            self._receipt = None
        if self._receipt is not None:
            self.registrar.unregister(self.comm, self._receipt)
            self._receipt = None
        self._state = 'closed'
