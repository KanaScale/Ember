"""Declared storage and current-process leases for CPU binding validation.

No CUDA or tensor library is imported. An allocator provider must return an
Allocation with the actual current BindingScope, and initialize must return
normally only after its initialization contract is satisfied. The caller must
drain all users before close(); this module does not synchronize a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope, require_text
from ember.bindings.gemm_calls import TensorView


_WIDTH = {'bfloat16': 2, 'float32': 4, 'int32': 4, 'int64': 8,
          'uint8': 1, 'float8_e4m3fn': 1, 'opaque': 1}
_INITIALIZATION = frozenset(('external', 'zero', 'workspace'))


@dataclass(frozen=True)
class StorageSpec:
    """Address-free storage declaration; aliases explicitly name their parent.

    Typed aliases of uint8/opaque storage are the explicit reinterpretation
    boundary. Other aliases must retain their parent's dtype. Alias contents
    inherit initialization, so aliases use initialization='external'.
    """
    name: str
    nbytes: int
    dtype: str
    alignment: int = 1
    initialization: str = 'external'
    alias_of: str | None = None
    alias_offset: int = 0

    def validate(self):
        require_text(self.name, 'storage name')
        if not isinstance(self.dtype, str) or self.dtype not in _WIDTH:
            raise ValueError('unsupported storage dtype')
        if type(self.nbytes) is not int or not 0 < self.nbytes < 2**64:
            raise ValueError('invalid storage extent')
        if (type(self.alignment) is not int or self.alignment < 1
                or self.alignment >= 2**64
                or self.alignment & (self.alignment - 1)):
            raise ValueError('alignment must be a positive power of two')
        if not isinstance(self.initialization, str) or self.initialization not in _INITIALIZATION:
            raise ValueError('unsupported initialization policy')
        if type(self.alias_offset) is not int or self.alias_offset < 0:
            raise ValueError('invalid alias offset')
        if self.nbytes % _WIDTH[self.dtype]:
            raise ValueError('storage extent is not dtype-aligned')
        if self.alias_of is None:
            if self.alias_offset:
                raise ValueError('root storage cannot have an alias offset')
        else:
            require_text(self.alias_of, 'alias parent')
            if self.alias_of == self.name or self.initialization != 'external':
                raise ValueError('invalid alias initialization or self-reference')


@dataclass(frozen=True)
class Allocation:
    address: int
    nbytes: int
    owner: object
    scope: BindingScope | None = None


@dataclass(frozen=True)
class ResourceInfo:
    """Read-only snapshot; valid only while its owning catalog is live."""
    name: str
    address: int
    nbytes: int
    dtype: str
    scope: BindingScope
    initialized: bool
    alignment: int
    alias_of: str | None
    root: str


def _ordered(specs):
    """Validate the complete declaration DAG before invoking any provider."""
    specs = tuple(specs)
    by_name = {}
    for spec in specs:
        if not isinstance(spec, StorageSpec):
            raise ValueError('expected StorageSpec')
        spec.validate()
        if spec.name in by_name:
            raise ValueError('duplicate storage declaration')
        by_name[spec.name] = spec
    for spec in specs:
        if spec.alias_of is not None:
            parent = by_name.get(spec.alias_of)
            if parent is None:
                raise ValueError('missing alias parent')
            if spec.alias_offset + spec.nbytes > parent.nbytes:
                raise ValueError('alias exceeds parent storage')
            if parent.dtype not in ('uint8', 'opaque', spec.dtype):
                raise ValueError('alias changes typed storage dtype')
            if spec.alias_offset % _WIDTH[spec.dtype]:
                raise ValueError('misaligned typed alias')
    ordered, remaining, done = [], list(specs), set()
    while remaining:
        ready = [s for s in remaining if s.alias_of is None or s.alias_of in done]
        if not ready:
            raise ValueError('cyclic storage aliases')
        # Preserve declaration order within a dependency level. Removing each
        # ready object separately scans thousands of dataclass instances.
        ordered.extend(ready)
        done.update(spec.name for spec in ready)
        remaining = [s for s in remaining if s.name not in done]
    return tuple(ordered)


class ResourceCatalog:
    """One-shot materialization with atomic publication and owned leases.

    provider.allocate(spec, scope) -> Allocation
    provider.initialize(spec, allocation, scope) -> None
    provider.release(allocation) -> None

    For external model tensors, allocate returns a lease over the existing
    tensor, initialize verifies it is ready, and release relinquishes that
    lease (not necessarily the model's allocation). No alias acquires a lease.
    allocate must clean up its own partial work if it raises before returning a
    lease. Scope and readiness are provider attestations, not pointer inspection.
    Provider initialize must raise on failure; successful return is its readiness
    attestation, not something this CPU code can independently prove on a GPU.
    """
    def __init__(self, scope: BindingScope):
        if not isinstance(scope, BindingScope):
            raise ValueError('expected BindingScope')
        scope.validate()
        self._scope = scope
        self._state = 'new'
        self._resources: dict[str, ResourceInfo] = {}
        self._specs: tuple[StorageSpec, ...] = ()
        self._leases: list[tuple[Allocation, object]] = []

    @property
    def scope(self):
        return self._scope

    @property
    def state(self):
        return self._state

    @property
    def names(self):
        self.require_live(self.scope)
        return tuple(self._resources)

    @property
    def declarations(self):
        self.require_live(self.scope)
        return self._specs

    def require_live(self, scope: BindingScope):
        self.scope.require_same(scope)
        if self._state != 'live':
            raise ValueError('resource catalog is not live')

    def materialize(self, specs, provider):
        if self._state != 'new':
            raise ValueError('catalog materialization is one-shot')
        ordered = _ordered(specs)
        for method in ('allocate', 'initialize', 'release'):
            if not callable(getattr(provider, method, None)):
                raise ValueError(f'provider missing {method}')
        self._state = 'materializing'
        resources = {}
        root_intervals = []
        try:
            for spec in ordered:
                if spec.alias_of is not None:
                    parent = resources[spec.alias_of]
                    address = parent.address + spec.alias_offset
                    if address % max(spec.alignment, _WIDTH[spec.dtype]):
                        raise ValueError('alias address violates alignment')
                    resource = ResourceInfo(spec.name, address, spec.nbytes,
                        spec.dtype, self.scope, parent.initialized, spec.alignment,
                        spec.alias_of, parent.root)
                else:
                    allocation = provider.allocate(spec, self.scope)
                    if not isinstance(allocation, Allocation):
                        raise ValueError('provider returned no Allocation lease')
                    if any(allocation is old for old, _ in self._leases):
                        raise ValueError('provider reused the same Allocation lease')
                    # Record ownership before any validation so malformed leases
                    # and initialization failures are still released.
                    self._leases.append((allocation, provider))
                    self.scope.require_same(allocation.scope)
                    if (type(allocation.address) is not int or allocation.address <= 0
                            or type(allocation.nbytes) is not int
                            or allocation.nbytes < spec.nbytes
                            or allocation.address + allocation.nbytes > 2**64
                            or allocation.address % max(spec.alignment, _WIDTH[spec.dtype])
                            or allocation.owner is None):
                        raise ValueError('invalid allocation range/alignment/owner')
                    start, end = allocation.address, allocation.address + allocation.nbytes
                    if any(start < old_end and old_start < end
                           for old_start, old_end in root_intervals):
                        raise ValueError('undeclared storage overlap; declare an alias')
                    root_intervals.append((start, end))
                    if provider.initialize(spec, allocation, self.scope) is not None:
                        raise ValueError('initialize must return None after readiness')
                    resource = ResourceInfo(spec.name, start, spec.nbytes,
                        spec.dtype, self.scope, True, spec.alignment, None, spec.name)
                resources[spec.name] = resource
        except BaseException as error:
            self._state = 'closed'
            failures = self._release_pending()
            if failures:
                raise BaseExceptionGroup('materialization and rollback failed',
                                         [error, *failures]) from None
            raise
        self._specs = ordered
        self._resources = resources
        self._state = 'live'
        return self

    def resource(self, name: str) -> ResourceInfo:
        self.require_live(self.scope)
        try:
            return self._resources[name]
        except (KeyError, TypeError):
            raise ValueError(f'undeclared storage: {name}') from None

    def resolve(self, view: TensorView, *, access='read') -> int:
        self.require_live(self.scope)
        if not isinstance(view, TensorView):
            raise ValueError('expected TensorView')
        if access not in ('read', 'write', 'readwrite'):
            raise ValueError('unsupported view access mode')
        view.validate()
        resource = self.resource(view.resource)
        if (not resource.initialized or resource.dtype != view.dtype
                or view.bytes_required > resource.nbytes):
            raise ValueError('uninitialized, dtype-incompatible or out-of-range view')
        address = resource.address + view.offset
        if address % _WIDTH[view.dtype]:
            raise ValueError('misaligned tensor view')
        if access != 'read':
            # A conservative, stride-based proof of non-overlap. Transposes and
            # padding are supported; ambiguous overlapping writes are rejected.
            span = 1
            for stride, count in sorted(zip(view.stride, view.shape)):
                if count > 1:
                    if stride < span:
                        raise ValueError('overlapping tensor write view')
                    span += (count - 1) * stride
        return address

    def _release_pending(self):
        failures, retained = [], []
        for allocation, provider in reversed(self._leases):
            try:
                provider.release(allocation)
            except BaseException as error:
                failures.append(error)
                retained.append((allocation, provider))
        self._leases = list(reversed(retained))
        return failures

    def close(self):
        """Invalidate immediately; release leases after the caller drains users.

        All releases are attempted. A failed release remains owned, and a later
        close retries only those failures. Successfully released leases are not
        released twice. Rebinding requires a new catalog and new generation.
        """
        if self._state == 'materializing':
            raise ValueError('cannot close during provider materialization')
        self._state = 'closed'
        self._resources.clear()
        self._specs = ()
        failures = self._release_pending()
        if failures:
            raise BaseExceptionGroup('resource release failed', failures)
