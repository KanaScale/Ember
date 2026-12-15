"""Conservative preparation-time validation and whole-slot scratch planning."""
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter

from ember.bindings.binding_identity import identity, require_text
from .resource_manifest import StorageSpec, _ordered
from .resource_schema import OperationSpec, ResourceSpec, describe


@dataclass(frozen=True)
class ResourcePlan:
    resources: tuple[ResourceSpec, ...]
    operations: tuple[OperationSpec, ...]
    slots: tuple[StorageSpec, ...]
    # resource id, backing slot, byte offset
    bindings: tuple[tuple[str, str, int], ...]
    strategy: str

    def description(self):
        return {**describe(self.resources, self.operations), 'plan_version': 1,
                'strategy': self.strategy, 'slots': [vars(s).copy() for s in self.slots],
                'bindings': [list(b) for b in self.bindings]}

    @classmethod
    def from_image(cls, saved):
        """Decode a checksummed SAVE plan without solving liveness or slot sharing again."""
        from .resource_schema import Requirement, ResourceUse
        if saved['version'] != 1 or saved['plan_version'] != 1:
            raise ValueError('unsupported image resource schema')
        resources = tuple(ResourceSpec(**{**r, 'storage': StorageSpec(**r['storage']) if r['storage'] else None})
                          for r in saved['resources'])
        operations = tuple(OperationSpec(o['id'], tuple(ResourceUse(**u) for u in o['uses']),
                                         tuple(o['after']), tuple(Requirement(**r) for r in o['requires']),
                                         o['serial_domain']) for o in saved['operations'])
        return cls(resources, operations, tuple(StorageSpec(**s) for s in saved['slots']),
                   tuple(map(tuple, saved['bindings'])), saved['strategy'])

    @property
    def digest(self):
        return identity(self.description())

    @property
    def storage_bytes(self):
        return sum(s.nbytes for s in self.slots)


def compile_plan(resources, operations=(), *, share_scratch=False, share_transients=False, capabilities=()):
    resources, operations = tuple(resources), tuple(operations)
    by_id = {}
    for resource in resources:
        if not isinstance(resource, ResourceSpec):
            raise ValueError('expected ResourceSpec')
        resource.validate()
        if resource.id in by_id:
            raise ValueError('duplicate resource id')
        by_id[resource.id] = resource
    ordered_storage = _ordered(r.storage for r in resources if r.storage is not None)
    roots = {}
    for spec in ordered_storage:
        roots[spec.name] = ((spec.name, 0) if spec.alias_of is None else
                            (roots[spec.alias_of][0], roots[spec.alias_of][1] + spec.alias_offset))
    by_op = {o.id: o for o in operations}
    if len(by_op) != len(operations):
        raise ValueError('duplicate operation id')
    order = TopologicalSorter()
    for op in operations:
        require_text(op.id, 'operation id')
        if any(parent not in by_op for parent in op.after):
            raise ValueError('cyclic or missing operation dependency')
        order.add(op.id, *op.after)
    ancestors, accesses, uses_by_resource, produced = {}, {}, {r.id: [] for r in resources}, {}
    for name in order.static_order():
        op = by_op[name]
        ancestors[name] = set(op.after).union(*(ancestors[p] for p in op.after))
        for requirement in op.requires:
            requirement.validate()
            if requirement.resource not in by_id:
                raise ValueError('requirement names unknown resource')
        for use in op.uses:
            resource = by_id.get(use.resource)
            if resource is None or resource.storage is None:
                raise ValueError('use requires a declared storage resource')
            if use.access not in ('read', 'write', 'readwrite', 'discard_write', 'scratch'):
                raise ValueError('unknown access mode')
            size = resource.storage.nbytes if use.nbytes is None else use.nbytes
            if (type(use.offset) is not int or type(size) is not int or size <= 0
                    or use.offset < 0 or use.offset + size > resource.storage.nbytes):
                raise ValueError('resource use outside storage')
            if use.access in ('read', 'readwrite') and not use.reads:
                raise ValueError('read requires an explicit content version')
            if use.access == 'discard_write' and use.reads is not None:
                raise ValueError('discard write cannot read previous contents')
            if use.access == 'scratch' and (resource.reuse != 'scratch' or use.reads or use.produces):
                raise ValueError('scratch cannot import or export persistent contents')
            if use.access not in ('read', 'scratch') and not use.produces:
                raise ValueError('write requires a produced content version')
            if use.access == 'read' and use.produces is not None:
                raise ValueError('read cannot produce contents')
            root, base = roots[use.resource]
            start, end = base + use.offset, base + use.offset + size
            if use.reads:
                producer = produced.get((root, use.reads))
                if producer is None:
                    if use.reads != 'initial' or by_id[root].restore_content == 'discard':
                        raise ValueError('read before content initialization')
                elif (producer[0] not in ancestors[op.id] or producer[1] > start or producer[2] < end):
                    raise ValueError('content producer does not precede/cover read')
            if use.produces:
                key = (root, use.produces)
                if key in produced or use.produces == 'initial':
                    raise ValueError('duplicate content version')
                produced[key] = (op.id, start, end)
            accesses.setdefault(root, []).append((op, use, start, end))
            uses_by_resource[use.resource].append((op, use))
    # Aliases share a root. Different roots cannot conflict before slot sharing.
    for root, history in accesses.items():
        for i, (op, use, start, end) in enumerate(history):
            for other, access, lo, hi in history[:i]:
                if start >= hi or lo >= end or (use.access == access.access == 'read'):
                    continue
                if other.id == op.id:
                    raise ValueError('overlapping uses in one operation; describe one readwrite use')
                if other.id not in ancestors[op.id] and op.id not in ancestors[other.id]:
                    if not (op.serial_domain and op.serial_domain == other.serial_domain
                            and use.access in ('discard_write', 'scratch')
                            and access.access in ('discard_write', 'scratch')):
                        raise ValueError('unordered overlapping resource access')
            if use.reads:
                producer = produced.get((root, use.reads))
                for other, access, lo, hi in history[:i]:
                    if (access.access != 'read' and lo < end and start < hi
                            and other.id in ancestors[op.id]
                            and (producer is None or producer[0] in ancestors[other.id])):
                        raise ValueError('content overwritten before its consumer')
    slots, assignments, shared = [], {}, {}
    aliased_roots = {roots[s.name][0] for s in ordered_storage if s.alias_of is not None}
    allowed = set(capabilities)
    for spec in ordered_storage:
        resource = by_id[spec.name]
        if spec.alias_of is not None:
            root, offset = roots[spec.name]
            assignments[spec.name] = (assignments[root][0], offset)
            continue
        uses = uses_by_resource[spec.name]
        domain = {op.serial_domain for op, _ in uses}
        reusable = (share_scratch and resource.reuse == 'scratch'
                    and resource.capability in allowed and spec.name not in aliased_roots
                    and len(domain) == 1 and '' not in domain and uses
                    and all(u.access in ('discard_write', 'scratch') and u.offset == 0
                            and u.nbytes in (None, spec.nbytes) for _, u in uses))
        # Retain allocator/provider, dtype and initialization semantics.
        key = (resource.owner, resource.capability, spec.dtype, spec.initialization,
               resource.address, tuple(domain)) if reusable else None
        same_op = {op.id for op, _ in uses}
        index = shared.get(key) if reusable else None
        if index is not None and same_op & shared[(key, 'ops')]:
            index = None
        if index is None:
            index = len(slots)
            slots.append(replace(spec, alias_of=None, alias_offset=0))
            if reusable:
                shared[key] = index
                shared[(key, 'ops')] = set(same_op)
        else:
            slots[index] = replace(slots[index], nbytes=max(slots[index].nbytes, spec.nbytes),
                                   alignment=max(slots[index].alignment, spec.alignment))
            shared[(key, 'ops')].update(same_op)
        assignments[spec.name] = (slots[index].name, 0)
    plan = ResourcePlan(resources, operations, tuple(slots),
                        tuple((r.id, *assignments[r.id]) for r in resources if r.storage is not None),
                        'shared-scratch' if share_scratch else 'dedicated')
    return _share_transients(plan, ancestors, uses_by_resource, allowed, aliased_roots) if share_transients else plan


def _share_transients(plan, ancestors, uses, allowed, aliased_roots):
    """Whole-slot best fit using the partial order, never topological indices.

    One invocation owns all transient contents until its consumers finish.
    A provider must serialize invocations on its stream. Alias roots stay
    dedicated until their complete view lifetimes can also be proven.
    """
    candidates = {}
    for resource in plan.resources:
        spec = resource.storage
        if (resource.reuse != 'transient' or resource.capability not in allowed
                or spec.alias_of is not None or resource.id in aliased_roots):
            continue
        accesses = uses[resource.id]
        writers = [(op, use) for op, use in accesses if use.access != 'read']
        # Single full producer plus zero or more readers. No imported state.
        if len(writers) != 1:
            continue
        producer, write = writers[0]
        if (write.access != 'discard_write' or write.offset != 0
                or write.nbytes not in (None, spec.nbytes)
                or any(use.access == 'read' and use.reads != write.produces for _, use in accesses)):
            continue
        # Each validated reader follows the sole producer. An entire lifetime
        # precedes another iff all its uses precede the other producer.
        candidates[resource.id] = (resource, ({op.id for op, _ in accesses}, ancestors[producer.id]))

    def separated(left, right):
        return left[0] <= right[1] or right[0] <= left[1]

    slots, members, remap = [], {}, {}
    for spec in plan.slots:
        candidate = candidates.get(spec.name)
        compatible = []
        if candidate:
            resource, lifetime = candidate
            key = (resource.owner, resource.capability, resource.address,
                   spec.dtype, spec.initialization)
            for index, (other_key, lifetimes) in members.items():
                if key == other_key and all(separated(lifetime, other) for other in lifetimes):
                    compatible.append(index)
        if compatible:
            index = min(compatible, key=lambda i: (max(0, spec.nbytes - slots[i].nbytes),
                                                   abs(slots[i].nbytes - spec.nbytes), i))
            slots[index] = replace(slots[index], nbytes=max(slots[index].nbytes, spec.nbytes),
                                   alignment=max(slots[index].alignment, spec.alignment))
            members[index][1].append(lifetime)
        else:
            index = len(slots)
            slots.append(spec)
            if candidate:
                members[index] = (key, [lifetime])
        remap[spec.name] = slots[index].name
    return replace(plan, slots=tuple(slots), strategy=plan.strategy + '+transient-lifetimes',
                   bindings=tuple((name, remap[slot], offset) for name, slot, offset in plan.bindings))


def storage_report(plan):
    """Address-free accounting; logical aliases never become budget credit."""
    dedicated = sum(r.storage.nbytes for r in plan.resources
                    if r.storage is not None and r.storage.alias_of is None)
    members = {slot.name: [] for slot in plan.slots}
    for name, slot, _ in plan.bindings:
        members[slot].append(name)
    return {'dedicated_bytes': dedicated, 'planned_bytes': plan.storage_bytes,
            'slot_reuse_bytes': dedicated - plan.storage_bytes,
            'slots': [{'name': slot.name, 'nbytes': slot.nbytes, 'dtype': slot.dtype,
                       'resources': members[slot.name]} for slot in plan.slots]}
