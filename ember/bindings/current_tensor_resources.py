"""Current-process tensor leases for ResourceCatalog; no torch import.

Sources are accessors, so replacing a model parameter or KV tensor is visible
at the next binding check, including through the catalog handed to existing
binding code. The caller must drain graph users before ``close``. This is
host-side identity validation, not CUDA readiness proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .binding_identity import BindingScope, require_text
from .gemm_calls import TensorView
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec


_WIDTH = {'bfloat16': 2, 'float32': 4, 'int32': 4, 'int64': 8, 'uint8': 1}


@dataclass(frozen=True)
class TensorSource:
    name: str
    get_tensor: Callable[[], object]
    alias_of: str | None = None


@dataclass(frozen=True)
class TensorSnapshot:
    name: str
    tensor_id: int
    storage_token: int
    storage_address: int
    storage_nbytes: int
    data_address: int
    offset_bytes: int
    span_bytes: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str


@dataclass
class _Lease:
    tensor: object | None


def _integer(value, label, *, allow_zero=False):
    if type(value) is not int or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f'invalid {label}')
    return value


def _snapshot(source: TensorSource, expected_device: str) -> TensorSnapshot:
    tensor = source.get_tensor()
    if tensor is None:
        raise ValueError(f'missing current tensor: {source.name}')
    try:
        storage = tensor.untyped_storage()
        storage_token = _integer(storage._cdata, 'storage identity')
        base = _integer(storage.data_ptr(), 'storage address')
        nbytes = _integer(storage.nbytes(), 'storage extent')
        data = _integer(tensor.data_ptr(), 'tensor address')
        offset = _integer(tensor.storage_offset(), 'storage offset', allow_zero=True)
        width = _integer(tensor.element_size(), 'element width')
        shape = tuple(tensor.shape)
        stride = tuple(tensor.stride())
        dtype_text = str(tensor.dtype)
        device = str(tensor.device)
    except (AttributeError, TypeError) as error:
        raise ValueError(f'unsupported tensor/storage API: {source.name}') from error
    dtype = dtype_text.removeprefix('torch.')
    if dtype not in _WIDTH or width != _WIDTH[dtype]:
        raise ValueError(f'unsupported tensor dtype: {source.name}')
    if device != expected_device:
        raise ValueError(f'tensor device mismatch: {source.name}')
    if not 1 <= len(shape) <= 4 or len(stride) != len(shape):
        raise ValueError(f'unsupported tensor rank: {source.name}')
    if any(type(x) is not int or x <= 0 for x in (*shape, *stride)):
        raise ValueError(f'unsupported tensor shape/stride: {source.name}')
    if nbytes % width:
        raise ValueError(f'bad storage dtype alignment: {source.name}')
    offset_bytes = offset * width
    span = width * (1 + sum((n - 1) * step for n, step in zip(shape, stride)))
    if data != base + offset_bytes or offset_bytes + span > nbytes:
        raise ValueError(f'tensor view exceeds or disagrees with storage: {source.name}')
    if base + nbytes > 2**64:
        raise ValueError(f'storage address overflow: {source.name}')
    return TensorSnapshot(source.name, id(tensor), storage_token, base, nbytes,
                          data, offset_bytes, span, shape, stride, dtype, device)


class _ExternalProvider:
    def __init__(self, owner: 'CurrentTensorResources'):
        self.owner = owner

    def allocate(self, spec: StorageSpec, scope: BindingScope) -> Allocation:
        self.owner.scope.require_same(scope)
        source = self.owner._sources[spec.name]
        current = _snapshot(source, self.owner.device)
        if current != self.owner._snapshots[spec.name]:
            raise ValueError(f'tensor changed during materialization: {spec.name}')
        lease = _Lease(source.get_tensor())
        if id(lease.tensor) != current.tensor_id:
            raise ValueError(f'tensor changed during lease acquisition: {spec.name}')
        return Allocation(current.storage_address, current.storage_nbytes, lease, scope)

    def initialize(self, spec: StorageSpec, allocation: Allocation, scope: BindingScope) -> None:
        self.owner.scope.require_same(scope)
        if _snapshot(self.owner._sources[spec.name], self.owner.device) != self.owner._snapshots[spec.name]:
            raise ValueError(f'tensor changed during initialization: {spec.name}')

    def release(self, allocation: Allocation) -> None:
        allocation.owner.tensor = None


class _CurrentResourceCatalog(ResourceCatalog):
    """Keep the existing catalog protocol while checking live accessors."""

    def __init__(self, owner: 'CurrentTensorResources'):
        super().__init__(owner.scope)
        self._owner = owner

    def require_live(self, scope: BindingScope) -> None:
        # ResourceCatalog.resource/resolve/names all dispatch through this
        # method. The owner check deliberately does not call catalog APIs.
        super().require_live(scope)
        self._owner._check_current_tensors()

    def resolve(self, view: TensorView, *, access='read') -> int:
        self.require_live(self.scope)
        self._owner._check_declared_view(view)
        return super().resolve(view, access=access)


class CurrentTensorResources:
    """Materialize explicit current tensor roots/aliases as external leases.

    ``device='cpu'`` is for CPU validation; production requires the exact
    ``cuda:<scope.device>``. Root specs cover their entire storage; alias specs
    cover the view's byte span. Equal/overlapping roots are rejected by the
    ResourceCatalog. Accessors must read the owning model/pool's current field.
    """

    def __init__(self, scope: BindingScope, sources, *, device: str | None = None):
        if not isinstance(scope, BindingScope):
            raise ValueError('expected BindingScope')
        scope.validate()
        device = f'cuda:{scope.device}' if device is None else device
        if device not in ('cpu', f'cuda:{scope.device}'):
            raise ValueError('expected current scope device')
        self.scope = scope
        self.device = device
        self._sources = {}
        for source in sources:
            if not isinstance(source, TensorSource):
                raise ValueError('expected TensorSource')
            require_text(source.name, 'tensor name')
            if not callable(source.get_tensor) or source.name in self._sources:
                raise ValueError('invalid or duplicate tensor accessor')
            self._sources[source.name] = source
        if not self._sources:
            raise ValueError('no tensor sources')
        self._snapshots = {name: _snapshot(src, device) for name, src in self._sources.items()}
        specs = []
        for name, src in self._sources.items():
            snap = self._snapshots[name]
            if src.alias_of is None:
                specs.append(StorageSpec(name, snap.storage_nbytes, snap.dtype))
            else:
                parent = self._sources.get(src.alias_of)
                if parent is None or parent.alias_of is not None:
                    raise ValueError(f'alias must name a root: {name}')
                root = self._snapshots[src.alias_of]
                if (snap.storage_token != root.storage_token or
                        snap.storage_address != root.storage_address or
                        snap.storage_nbytes != root.storage_nbytes or
                        snap.device != root.device):
                    raise ValueError(f'alias does not share root storage: {name}')
                specs.append(StorageSpec(name, snap.span_bytes, snap.dtype,
                                         alias_of=src.alias_of, alias_offset=snap.offset_bytes))
        self.catalog = _CurrentResourceCatalog(self).materialize(specs, _ExternalProvider(self))

    def _check_current_tensors(self) -> None:
        for name, source in self._sources.items():
            if _snapshot(source, self.device) != self._snapshots[name]:
                raise ValueError(f'current tensor/storage changed: {name}')

    def require_current(self, scope: BindingScope) -> None:
        self.catalog.require_live(scope)

    def view(self, name: str, scope: BindingScope) -> TensorView:
        self.require_current(scope)
        if name not in self._sources:
            raise ValueError(f'unknown tensor: {name}')
        snap = self._snapshots[name]
        if snap.dtype == 'uint8':
            raise ValueError('uint8 tensor has no TensorView ABI')
        offset = 0 if self._sources[name].alias_of is not None else snap.offset_bytes
        return TensorView(name, offset, snap.shape, snap.stride, snap.dtype)

    def _check_declared_view(self, view: TensorView) -> None:
        if not isinstance(view, TensorView):
            raise ValueError('expected TensorView')
        if view.resource not in self._sources:
            raise ValueError('unknown current tensor')
        view.validate()
        snap = self._snapshots[view.resource]
        start = 0 if self._sources[view.resource].alias_of is not None else snap.offset_bytes
        if (view.dtype != snap.dtype or view.offset < start or
                view.bytes_required > start + snap.span_bytes):
            raise ValueError('view exceeds declared current tensor')

    def resolve(self, view: TensorView, scope: BindingScope, *, access='read') -> int:
        self.require_current(scope)
        return self.catalog.resolve(view, access=access)

    def close(self) -> None:
        self.catalog.close()
