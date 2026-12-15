"""Rank-local binding and leases; allocation remains with backend providers.

Only preparation/teardown uses the registry. Hot execution uses retained tensors
and the existing worker stream protocol, not a per-token resource traversal.
"""
from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope
from .resource_manifest import Allocation, ResourceCatalog, _WIDTH


class _SlotProvider:
    """Retain the provider's actual lease, including excess backing capacity."""
    def __init__(self, provider):
        self.provider = provider
        self.allocation = None

    def allocate(self, spec, scope):
        self.allocation = self.provider.allocate(spec, scope)
        return self.allocation

    def initialize(self, spec, allocation, scope):
        return self.provider.initialize(spec, allocation, scope)

    def release(self, allocation):
        return self.provider.release(allocation)


@dataclass(frozen=True)
class CompletionToken:
    scope: BindingScope
    domain: str
    epoch: int
    complete: object


class BoundResourceSet:
    def __init__(self, plan, scope, provider):
        scope.validate()
        self.plan, self.scope, self.provider = plan, scope, provider
        self._slots = {s.name: s for s in plan.slots}
        self._bindings = {name: (slot, offset) for name, slot, offset in plan.bindings}
        self._catalogs, self._owners, self._facets = {}, {}, {}
        self._allocations = {}
        self._specs = {r.id: r for r in plan.resources}
        self._alignments = {}
        for logical, physical, at in plan.bindings:
            spec = self._specs[logical].storage
            self._alignments.setdefault(physical, []).append((at, max(spec.alignment, _WIDTH[spec.dtype])))
        self._external = {}
        self._pins, self._pending, self._epochs = {}, {}, {}
        self._closed = False

    def _live(self, scope):
        self.scope.require_same(scope)
        if self._closed:
            raise RuntimeError('resource bindings are closed')

    def bind(self, name):
        """Materialize on first use to retain the established allocation order."""
        self._live(self.scope)
        slot, offset = self._bindings[name]
        if slot not in self._catalogs:
            provider = _SlotProvider(self.provider)
            catalog = ResourceCatalog(self.scope).materialize((self._slots[slot],), provider)
            current = provider.allocation
            try:
                for other in self._allocations.values():
                    if (current.address < other.address + other.nbytes
                            and other.address < current.address + current.nbytes):
                        raise ValueError('provider returned undeclared overlapping slots')
                # Catalog materializes physical roots only. Validate all logical
                # views before publishing this root, including typed aliases.
                for at, alignment in self._alignments[slot]:
                    if (current.address + at) % alignment:
                        raise ValueError('logical resource address violates alignment')
            except BaseException:
                catalog.close()
                raise
            self._catalogs[slot] = catalog
            self._allocations[slot] = current
            self._owners[slot] = current.owner
        self._facets.setdefault(name, set()).add('address')
        return self._owners[slot], offset

    def publish(self, name, facet, scope):
        from .resource_schema import Requirement
        self._live(scope)
        Requirement(name, facet).validate()
        if name not in self._specs:
            raise ValueError('unknown resource')
        if 'address' not in self._facets.get(name, ()):
            raise ValueError('resource must be bound before publication')
        self._facets.setdefault(name, set()).add(facet)

    def bind_external(self, name, owner, scope):
        """Retain a provider's current handle owner; never serialize the handle."""
        self._live(scope)
        if (name not in self._specs or self._specs[name].kind == 'storage'
                or owner is None or name in self._external):
            raise ValueError('invalid or repeated external resource binding')
        self._external[name] = owner
        self._facets[name] = {'address'}

    def require(self, requirements, scope):
        self._live(scope)
        for requirement in requirements:
            requirement.validate()
            if requirement.facet not in self._facets.get(requirement.resource, ()):
                raise RuntimeError(f'resource not ready: {requirement}')

    def pin_graph(self, graph_id, names):
        self._live(self.scope)
        if graph_id in self._pins:
            raise ValueError('graph already pinned')
        slots = set()
        for name in names:
            if name in self._external:
                slots.add(name)
                continue
            slot, _ = self._bindings[name]
            if slot not in self._catalogs:
                raise ValueError('cannot pin unbound resource')
            slots.add(slot)
        self._pins[graph_id] = slots

    def unpin_graph(self, graph_id):
        # Caller destroys the graph before relinquishing the address lease.
        self._live(self.scope)
        del self._pins[graph_id]

    def graph_is_pinned(self, graph_id):
        return graph_id in self._pins

    def submitted(self, token):
        self._live(token.scope)
        if (not token.domain or type(token.epoch) is not int or token.epoch < 0
                or not callable(token.complete)):
            raise ValueError('invalid completion token')
        previous = self._pending.get(token.domain)
        if previous is not None and not previous.complete():
            raise RuntimeError('previous domain access has not completed')
        if token.epoch <= self._epochs.get(token.domain, -1):
            raise ValueError('stale completion epoch')
        self._epochs[token.domain] = token.epoch
        self._pending[token.domain] = token

    def close(self):
        if self._closed and not self._catalogs:
            return
        if self._pins:
            raise RuntimeError('graphs still reference resource addresses')
        if any(not token.complete() for token in self._pending.values()):
            raise RuntimeError('resource access still in flight')
        self._closed = True
        failures = []
        for name, catalog in reversed(tuple(self._catalogs.items())):
            try:
                catalog.close()
            except BaseException as error:
                failures.append(error)
            else:
                del self._catalogs[name]
                self._allocations.pop(name, None)
                self._owners.pop(name, None)
        self._facets.clear()
        if not failures:
            self._external.clear()
        if failures:
            raise BaseExceptionGroup('resource close failed', failures)

    def addresses(self):
        return {name: self._catalogs[slot].resource(slot).address + offset
                for name, (slot, offset) in self._bindings.items() if slot in self._catalogs}


class TensorSlotProvider:
    """Tensor allocation adapter. Import torch only when a slot is materialized."""
    def __init__(self, device='cuda', *, pin_memory=False):
        self.device, self.tensors = device, {}
        self.pin_memory = pin_memory

    def allocate(self, spec, scope):
        import torch
        dtype = getattr(torch, spec.dtype)
        width = torch.empty((), dtype=dtype).element_size()
        factory = torch.zeros if spec.initialization == 'zero' else torch.empty
        tensor = factory(spec.nbytes // width, dtype=dtype, device=self.device, pin_memory=self.pin_memory)
        self.tensors[spec.name] = tensor
        return Allocation(tensor.data_ptr(), tensor.numel() * tensor.element_size(), tensor, scope)

    def initialize(self, spec, allocation, scope):
        # StorageSpec initialization is satisfied by allocation on the current
        # stream. GPU completion/content readiness is NOT published here.
        pass

    def owner(self, name):
        return self.tensors[name]

    def release(self, allocation):
        for name, tensor in tuple(self.tensors.items()):
            if tensor is allocation.owner:
                del self.tensors[name]
                return


def workspace_scope():
    import os
    import uuid
    import torch
    import torch.distributed as dist
    rank = dist.get_rank() if dist.is_initialized() else 0
    size = dist.get_world_size() if dist.is_initialized() else 1
    return BindingScope(rank, size, 'attention-workspace', uuid.uuid4().hex,
                        torch.cuda.current_device(), f'process:{os.getpid()}', 'workspace-v1')
