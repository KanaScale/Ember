"""Address-free resource contracts. No tensor/CUDA imports or live callbacks."""
from dataclasses import dataclass

from ember.bindings.binding_identity import identity, require_text
from .resource_manifest import StorageSpec


@dataclass(frozen=True)
class ResourceSpec:
    id: str
    owner: str
    storage: StorageSpec | None = None
    kind: str = 'storage'
    scope: str = 'rank'
    address: str = 'fixed'
    restore_storage: str = 'recreate'
    restore_content: str = 'discard'
    reuse: str = 'exclusive'
    capability: str = ''

    def validate(self):
        require_text(self.id, 'resource id')
        require_text(self.owner, 'resource owner')
        if self.kind not in ('storage', 'external_handle', 'graph_exec'):
            raise ValueError('unknown resource kind')
        if self.scope not in ('model', 'rank', 'bucket', 'request', 'execution'):
            raise ValueError('unknown resource scope')
        if self.address not in ('fixed', 'indirect', 'none'):
            raise ValueError('unknown address policy')
        if self.restore_storage not in ('recreate', 'rebind', 'external'):
            raise ValueError('unknown storage restore policy')
        if self.restore_content not in ('discard', 'zero', 'reload', 'external'):
            raise ValueError('unknown content restore policy')
        if self.reuse not in ('exclusive', 'scratch', 'transient'):
            raise ValueError('unknown reuse policy')
        if self.kind == 'storage':
            if not isinstance(self.storage, StorageSpec) or self.storage.name != self.id:
                raise ValueError('storage declaration must match resource id')
            self.storage.validate()
        elif self.storage is not None or self.reuse != 'exclusive':
            raise ValueError('handles cannot have storage or scratch reuse')
        if self.reuse == 'scratch':
            require_text(self.capability, 'scratch backend capability')
            if self.storage.alias_of is not None or self.restore_content != 'discard':
                raise ValueError('scratch must be a root with disposable contents')
        if self.reuse == 'transient':
            require_text(self.capability, 'transient provider capability')
            if self.restore_content != 'discard' or self.scope != 'execution':
                raise ValueError('transient contents must be local to one execution')


@dataclass(frozen=True)
class Requirement:
    resource: str
    facet: str = 'address'

    def validate(self):
        require_text(self.resource, 'required resource')
        if self.facet not in ('address', 'content', 'backend', 'group'):
            raise ValueError('unknown readiness facet')


@dataclass(frozen=True)
class ResourceUse:
    """scratch is opaque temporary access: no incoming/outgoing content version.

    Unlike discard_write, scratch does not promise to initialize every byte.
    Its backend must guarantee that no old contents survive between invocations.
    """
    resource: str
    access: str
    offset: int = 0
    nbytes: int | None = None
    reads: str | None = None
    produces: str | None = None


@dataclass(frozen=True)
class OperationSpec:
    id: str
    uses: tuple[ResourceUse, ...] = ()
    after: tuple[str, ...] = ()
    requires: tuple[Requirement, ...] = ()
    # A provider-enforced domain: every invocation completes before another
    # invocation starts, including plan/warmup/capture/diagnostic invocations.
    serial_domain: str = ''


def describe(resources, operations):
    # All leaf fields are scalars. Copy the flat records once, without
    # recursively converting nested tuples a second time.
    return {'version': 1, 'resources': [{**vars(r), 'storage': vars(r.storage).copy() if r.storage else None}
                                        for r in resources],
            'operations': [{**vars(o), 'uses': [vars(u).copy() for u in o.uses],
                            'after': list(o.after), 'requires': [vars(r).copy() for r in o.requires]}
                           for o in operations]}


def schema_identity(resources, operations):
    return identity(describe(resources, operations))
