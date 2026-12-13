"""Backend-owned, serializable initialization requirements (no CUDA imports)."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class InitResource:
    name: str
    policy: str
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class InitContract:
    backend: str
    revision: int
    resources: tuple[InitResource, ...]

    def __post_init__(self):
        ready = set()
        for resource in self.resources:
            if resource.name in ready or not set(resource.requires) <= ready:
                raise ValueError("initialization resources must have unique names and dependency order")
            ready.add(resource.name)

    def identity(self):
        # JSON-compatible even before writing an archive.
        return {"backend": self.backend, "revision": self.revision,
                "resources": [{**asdict(r), "requires": list(r.requires)} for r in self.resources]}

    def resource_schema(self):
        """Describe the existing ordered protocol, without reordering driver events."""
        from ember.resources.resource_schema import ResourceSpec, OperationSpec, Requirement
        specs = tuple(ResourceSpec(r.name, self.backend, kind='external_handle',
                      address='none', restore_storage='rebind', restore_content='external')
                      for r in self.resources)
        operations = tuple(OperationSpec(f'init:{r.name}',
            after=(f'init:{self.resources[i - 1].name}',) if i else (),
            requires=tuple(Requirement(name, 'backend') for name in r.requires))
            for i, r in enumerate(self.resources))
        return specs, operations


@dataclass
class BoundInitPlan:
    """Current-process owners implement the declared preparation and reset steps.

    prepare runs before record/replay; reset runs after it, before graph handover.
    Neither callback may execute the model or replace parameter/KV storage.
    """
    contract: InitContract
    prepare: object
    reset: object
