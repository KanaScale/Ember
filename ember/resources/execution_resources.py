"""Borrow existing execution storage into a rank-local resource contract.

Construction, publication and graph leases run at lifecycle boundaries only.
No tensor allocation, transfer or synchronization is performed here.
"""
from ember.bindings.binding_identity import identity
from .resource_manifest import Allocation, StorageSpec
from .resource_plan import ResourcePlan, compile_plan
from .resource_runtime import BoundResourceSet
from .resource_schema import OperationSpec, Requirement, ResourceSpec


class _BorrowedStorage:
    def __init__(self, roots):
        self.roots = roots

    def allocate(self, spec, scope):
        storage = self.roots[spec.name]
        return Allocation(storage.data_ptr(), storage.nbytes(), storage, scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        pass  # The model/backend remains the allocator owner.


class ExecutionResources:
    def __init__(self, scope):
        self.scope = scope
        self.specs, self.views, self.roots, self.handles = [], {}, {}, {}
        self._storage_ids, self._fixed_addresses = {}, {}
        self._groups, self._ready = {}, {}
        self.bound = None
        self.contracts = {}
        self._residency = {}

    def residency(self, tensor, report):
        root = self._storage_ids[(str(tensor.device), tensor.untyped_storage().data_ptr())]
        self._residency[root] = report

    def contract(self, name, description):
        self.contracts[name] = description

    def tensor(self, name, tensor, *, owner, content='discard', bucket=None):
        storage = tensor.untyped_storage()
        memory = 'device' if tensor.is_cuda else ('host_pinned' if tensor.is_pinned() else 'host')
        self.views[name] = dict(dtype=str(tensor.dtype), shape=list(tensor.shape),
            stride=list(tensor.stride()), offset=tensor.storage_offset() * tensor.element_size(),
            memory=memory)
        address = 'fixed' if tensor.is_cuda else 'indirect'
        if tensor.numel() == 0:
            self.handle(name, tensor, owner=owner, pointers={}, bucket=bucket)
            return
        key = (str(tensor.device), storage.data_ptr())
        root = self._storage_ids.get(key)
        if root is None:
            root = f'storage:{name}'
            self._storage_ids[key] = root
            self.roots[root] = storage
            self.specs.append(ResourceSpec(root, owner, StorageSpec(root, storage.nbytes(), 'uint8'),
                address=address, restore_content=content))
        # Describe the physical span of strided views, not numel * element_size.
        extent = (1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size() if tensor.numel() else 1
        self.specs.append(ResourceSpec(name, owner,
            StorageSpec(name, extent, 'uint8', alias_of=root, alias_offset=self.views[name]['offset']),
            scope='bucket' if bucket is not None else 'rank', address=address,
            restore_content=content))
        self._groups.setdefault(bucket, []).append(name)
        if tensor.is_cuda:
            self._fixed_addresses[name] = tensor.data_ptr()
        if content in ('reload', 'external'):
            self._ready[name] = 'content'

    def handle(self, name, handle, *, owner, pointers, bucket=None):
        self.specs.append(ResourceSpec(name, owner, kind='external_handle',
            address='indirect', restore_storage='rebind', restore_content='external'))
        self.handles[name] = handle
        self.views[name] = {**self.views.get(name, {}), 'pointer_names': sorted(pointers)}
        self._fixed_addresses.update(pointers)
        self._groups.setdefault(bucket, []).append(name)
        self._ready[name] = 'group'

    def _saved_plan(self, plan, operations):
        """Consume the v2 archive's compiled dedicated slots and view offsets.

        ExecutionResources emits roots and direct views only. Never trust an
        archived redirection, size or alias, even with a matching digest.
        """
        if plan.get('plan_version') != 1 or plan.get('strategy') != 'dedicated':
            raise ValueError('unsupported execution binding plan')
        storage = {s.id: s.storage for s in self.specs if s.storage is not None}
        roots = {k: s for k, s in storage.items() if s.alias_of is None}
        if len(storage) + len(self.handles) != len(self.specs):
            raise ValueError('duplicate execution resource')
        bindings = plan['bindings']
        if len(bindings) != len(storage) or len(plan['slots']) != len(roots):
            raise ValueError('execution binding count differs from SAVE')
        for slot, spec in zip(plan['slots'], roots.values()):
            if slot != vars(spec):
                raise ValueError('execution slot differs from SAVE')
        for (name, root, offset), spec in zip(bindings, storage.values()):
            if (name != spec.name or root != (spec.alias_of or name)
                    or type(offset) is not int or offset != spec.alias_offset
                    or offset < 0 or offset + spec.nbytes > roots[root].nbytes):
                raise ValueError('execution binding differs from SAVE')
        return ResourcePlan(tuple(self.specs), operations, tuple(roots.values()),
                            tuple(map(tuple, bindings)), 'dedicated')

    def seal(self, saved_plan=None):
        addresses = tuple(Requirement(r.id) for r in self.specs)
        self.ready_requirements = tuple(Requirement(name, facet) for name, facet in self._ready.items())
        operations = (OperationSpec('graph.bind', requires=addresses),
                      OperationSpec('worker.ready', after=('graph.bind',), requires=self.ready_requirements))
        self._plan_description = None
        self.plan = (compile_plan(tuple(self.specs), operations) if saved_plan is None
                     else self._saved_plan(saved_plan, operations))
        self.bound = BoundResourceSet(self.plan, self.scope, _BorrowedStorage(self.roots))
        for spec in self.specs:
            if spec.kind == 'storage':
                self.bound.bind(spec.id)
            else:
                self.bound.bind_external(spec.id, self.handles[spec.id], self.scope)
        self.bound.require(addresses, self.scope)

    def description(self):
        # The sealed plan is immutable. Reuse its encoding for the digest and
        # the manifest comparison, then drop it before request processing.
        if self._plan_description is None:
            self._plan_description = self.plan.description()
        result = {'version': 1, 'plan': self._plan_description, 'views': self.views}
        if self.contracts:
            result['contracts'] = self.contracts
        return result

    @property
    def digest(self):
        return identity(self.description())

    def memory_report(self):
        """Actual borrowed storage, counted once across views and providers."""
        roots = {spec.id: spec for spec in self.specs
                 if spec.storage is not None and spec.storage.alias_of is None}
        groups, total, virtual_total = {}, 0, 0
        for root, spec in roots.items():
            views = [r.id for r in self.specs
                     if r.storage is not None and r.storage.alias_of == root]
            memory = self.views[views[0]]['memory']
            key = (memory, spec.owner)
            group = groups.setdefault(key, {'memory': memory, 'owner': spec.owner,
                                            'storage_bytes': 0, 'storages': 0, 'views': 0})
            nbytes = self.roots[root].nbytes()
            virtual_total += nbytes
            if root in self._residency:
                nbytes = self._residency[root]()['resident_bytes']
            group['storage_bytes'] += nbytes
            group['storages'] += 1
            group['views'] += len(views)
            total += nbytes
        return {'storage_bytes': total, 'virtual_bytes': virtual_total, 'groups': list(groups.values())}

    def addresses(self):
        # CPU staging addresses are intentionally rebound in each process.
        return dict(self._fixed_addresses)

    def publish_ready(self):
        """Caller has consumed weights and completed backend/group startup."""
        self._plan_description = None
        for requirement in self.ready_requirements:
            self.bound.publish(requirement.resource, requirement.facet, self.scope)
        self.bound.require(self.ready_requirements, self.scope)

    def pin_graph(self, bucket):
        self.bound.pin_graph(str(bucket), self._groups.get(None, []) + self._groups.get(bucket, []))

    def unpin_graph(self, bucket):
        if self.bound.graph_is_pinned(str(bucket)):
            self.bound.unpin_graph(str(bucket))

    def close(self):
        self.bound.close()
        self.roots.clear()
        self.handles.clear()
        self._residency.clear()
