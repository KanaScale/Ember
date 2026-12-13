"""Rank-local function resources for semantic graph binding (CPU contract).

The loader, not an archive, supplies CurrentKernel after verifying its binary,
ABI and live CUDA context. This module checks the loader's report; it does not
load CUDA, authenticate a native handle, synchronize work or instantiate graphs.
An owner is a module lease, retained until close after the caller drains graphs.
"""
from dataclasses import dataclass
from functools import lru_cache

from ember.bindings.binding_identity import BindingScope, identity, require_hash, require_text
from .graph_template import KernelSpec, KernelVariant


@lru_cache(maxsize=4096)
def _variant_fields(binary_sha256, abi_sha256, symbol):
    require_hash(binary_sha256, 'kernel binary identity')
    require_hash(abi_sha256, 'kernel ABI identity')
    require_text(symbol, 'kernel symbol')


def _variant(value):
    if not isinstance(value, KernelVariant):
        raise ValueError('invalid kernel variant')
    fields = (value.binary_sha256, value.abi_sha256, value.symbol)
    if all(type(v) is str for v in fields):
        _variant_fields(*fields)
    else:
        _variant_fields.__wrapped__(*fields)


def _attributes(values):
    if not isinstance(values, (tuple, list)):
        raise ValueError('invalid kernel attributes')
    result = []
    seen = set()
    for pair in values:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('invalid kernel attribute')
        name, value = pair
        require_text(name, 'kernel attribute name')
        if name in seen or type(value) is not int or not -(2**63) <= value < 2**64:
            raise ValueError('duplicate or invalid kernel attribute')
        seen.add(name)
        result.append((name, value))
    return tuple(sorted(result))


@dataclass(frozen=True)
class KernelRequirement:
    key: str
    variants: tuple[KernelVariant, ...]
    attributes: tuple[tuple[str, int], ...] = ()
    compiler_identity: str = ''

    def __post_init__(self):
        if not isinstance(self.variants, (tuple, list)):
            raise ValueError('invalid rank variants')
        object.__setattr__(self, 'variants', tuple(self.variants))
        object.__setattr__(self, 'attributes', _attributes(self.attributes))
        self.validate()

    def validate(self):
        require_text(self.key, 'logical kernel key')
        require_text(self.compiler_identity, 'compiler compatibility identity')
        if not self.variants:
            raise ValueError('missing rank variants')
        for variant in self.variants:
            _variant(variant)
        if len({variant.abi_sha256 for variant in self.variants}) != 1:
            raise ValueError('rank variants disagree on the declared ABI')
        _attributes(self.attributes)

    @property
    def identity(self):
        self.validate()
        return identity(dict(key=self.key, variants=[vars(v) for v in self.variants],
                             attributes=self.attributes, compiler_identity=self.compiler_identity))

    @classmethod
    def from_spec(cls, spec, *, attributes=(), compiler_identity):
        """Bridge an existing typed ABI; no function handles come from the spec."""
        if not isinstance(spec, KernelSpec):
            raise ValueError('invalid kernel spec')
        for argument in spec.arguments:
            argument.validate()
        for variant in spec.variants:
            _variant(variant)
        if any(v.abi_sha256 != spec.abi_sha256 for v in spec.variants):
            raise ValueError('kernel spec ABI does not match variants')
        return cls(spec.name, spec.variants, attributes, compiler_identity)


@dataclass(frozen=True)
class CurrentKernel:
    key: str
    scope: BindingScope
    variant: KernelVariant
    function: object
    owner: object
    attributes: tuple[tuple[str, int], ...] = ()
    compiler_identity: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'attributes', _attributes(self.attributes))
        self.validate()

    def validate(self):
        require_text(self.key, 'logical kernel key')
        if not isinstance(self.scope, BindingScope):
            raise ValueError('missing current kernel scope')
        self.scope.validate()
        _variant(self.variant)
        require_text(self.compiler_identity, 'compiler compatibility identity')
        if (self.function is None or isinstance(self.function, bool)
                or isinstance(self.function, (str, bytes, float, complex, list, tuple, dict, set))
                or type(self.function) is int and self.function <= 0 or self.owner is None):
            raise ValueError('missing live function or owner lease')
        _attributes(self.attributes)


class KernelRegistry:
    """One initialization epoch, with explicit loader and release boundaries.

    ``register`` accepts an already loaded function and transfers its lease on
    success only. ``load`` calls ``provider.load(requirement, scope)`` and uses
    ``provider.release(current)`` for rollback/close. Each distinct owner object
    denotes one lease, released once even if several functions share it.
    Release must be safe to retry after an exception; only a successful return
    acknowledges that the lease is released. Failed cleanup keeps ownership and
    permanently closes the execution interface until destruction.

    Attribute names must be explicitly supported by the backend. Values and
    compiler keys must match exactly; the backend additionally validates native
    CUDA attribute domains and the reported binary/context identity.
    """

    def __init__(self, scope, *, supported_attributes=(), release=None):
        if not isinstance(scope, BindingScope):
            raise ValueError('missing registry scope')
        scope.validate()
        if isinstance(supported_attributes, (str, bytes)):
            raise ValueError('invalid supported attributes')
        names = tuple(supported_attributes)
        for name in names:
            require_text(name, 'supported attribute')
        if len(set(names)) != len(names) or release is not None and not callable(release):
            raise ValueError('invalid registry capabilities/release callback')
        self.scope = scope
        self.supported_attributes = frozenset(names)
        self._release = release
        self._entries = {}
        self._leases = {}  # owner identity -> (representative CurrentKernel, release)
        self._closed = False

    def require_live(self, scope):
        if self._closed:
            raise ValueError('kernel registry is closed')
        self.scope.require_same(scope)

    def _check_attributes(self, attributes):
        if any(name not in self.supported_attributes for name, _ in attributes):
            raise ValueError('unsupported kernel execution attribute')

    def _requirement(self, requirement):
        self.require_live(self.scope)
        if not isinstance(requirement, KernelRequirement):
            raise ValueError('invalid kernel requirement')
        requirement.validate()
        if len(requirement.variants) != self.scope.world_size:
            raise ValueError('kernel variants do not cover binding world size')
        self._check_attributes(requirement.attributes)

    def _match(self, current, requirement):
        if (current.key != requirement.key
                or current.variant != requirement.variants[self.scope.rank]
                or current.compiler_identity != requirement.compiler_identity
                or current.attributes != requirement.attributes):
            raise ValueError('kernel variant/ABI/compiler/attributes mismatch')

    def _register(self, current, release):
        self.require_live(self.scope)
        if not isinstance(current, CurrentKernel):
            raise ValueError('missing current kernel')
        current.validate()
        self.scope.require_same(current.scope)
        self._check_attributes(current.attributes)
        if current.key in self._entries:
            raise ValueError('duplicate current kernel key')
        lease = self._leases.get(id(current.owner))
        if lease is not None and lease[1] != release:
            raise ValueError('shared module lease has inconsistent release callback')
        self._entries[current.key] = current
        self._leases.setdefault(id(current.owner), (current, release))
        return current

    def register(self, current):
        return self._register(current, self._release)

    def load(self, requirement, provider):
        """Load through a provider; reject and release newly returned bad leases."""
        self._requirement(requirement)
        if requirement.key in self._entries:
            raise ValueError('duplicate current kernel key')
        load = getattr(provider, 'load', None)
        release = getattr(provider, 'release', None)
        if not callable(load) or not callable(release):
            raise ValueError('kernel provider requires load and release')
        current = load(requirement, self.scope)
        try:
            if not isinstance(current, CurrentKernel):
                raise ValueError('loader did not return CurrentKernel')
            current.validate()
            self.scope.require_same(current.scope)
            self._match(current, requirement)
            return self._register(current, release)
        except BaseException as error:
            if isinstance(current, CurrentKernel) and id(current.owner) not in self._leases:
                try:
                    release(current)
                except BaseException as cleanup:
                    # Keep the failed lease reachable for explicit cleanup.
                    # No current functions may be used after rollback failure.
                    self._leases[id(current.owner)] = (current, release)
                    self._closed = True
                    self._entries.clear()
                    raise BaseExceptionGroup('kernel load and rollback failed', [error, cleanup]) from None
            raise

    def resolve(self, requirement):
        self._requirement(requirement)
        current = self._entries.get(requirement.key)
        if current is None:
            raise ValueError('missing current kernel')
        self.scope.require_same(current.scope)
        self._match(current, requirement)
        return current

    def resolve_spec(self, spec, *, attributes=(), compiler_identity):
        return self.resolve(KernelRequirement.from_spec(
            spec, attributes=attributes, compiler_identity=compiler_identity))

    def variants_for(self, requirements):
        """Produce RankBinding.kernels only after resolving each current function."""
        self.require_live(self.scope)
        result = {}
        for requirement in requirements:
            current = self.resolve(requirement)
            if current.key in result:
                raise ValueError('duplicate requested kernel key')
            result[current.key] = current.variant
        return result

    def close(self):
        """Release module leases after external graph drain/destroy.

        This never synchronizes CUDA. The caller must destroy graphs and finish
        GPU use first. After close, previously returned function references are
        invalid for use even if an external Python reference still exists.
        Failed leases remain owned for a later close retry; successful releases
        are never replayed. After all leases are released, close is a no-op.
        """
        self._closed = True
        self._entries.clear()
        errors = []
        for owner_id, (current, release) in reversed(list(self._leases.items())):
            try:
                if release is not None:
                    release(current)
            except BaseException as error:
                errors.append(error)
            else:
                del self._leases[owner_id]
        if errors:
            raise BaseExceptionGroup('kernel lease release failed', errors)
