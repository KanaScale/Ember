"""CPU binding integration for typed kernels, memory, events and outputs.

No old rank archive is an input. The result is a backend-neutral plan, NOT a
Foundry .ert or a CUDA executable. A real backend must create local events,
apply every edge/attribute, instantiate, and report completion before Ready.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from ember.bindings.binding_identity import BindingScope, identity, require_text
from ember.bindings.binding_provenance import validate_sources
from ember.bindings.gemm_calls import TensorView
from .graph_template import Edge, GraphTemplate, RankBinding, Resource, bind
from .graph_template import KernelVariant
from .kernel_registry import KernelRequirement
from ember.bindings.collective_binding import PUSH_SYMBOL, PULL_SYMBOL


@dataclass(frozen=True)
class MemsetRecipe:
    id: int
    destination: TensorView
    value: int = 0
    element_size: int = 1


@dataclass(frozen=True)
class CopyRecipe:
    id: int
    source: TensorView
    destination: TensorView


@dataclass(frozen=True)
class EventRecipe:
    id: int
    event: str
    action: str
    flags: int = 0


@dataclass(frozen=True)
class OutputRecipe:
    name: str
    view: TensorView


def collective_abi_identity(algorithm):
    layouts = {
        'push': ('<QQII6QI4x', ('input', 'output', 'nvec', 'rank', 'push_slots[4]', 'epoch', 'mc_workspace', 'slot_bytes', 'padding')),
        'pull': ('<QIIQ10Q', ('output', 'nvec', 'rank', 'table_row', 'semaphores[4]', 'buffers[4]', 'mc_semaphore', 'mc_workspace'))}
    if algorithm not in layouts:
        raise ValueError('unsupported collective ABI')
    return identity(dict(algorithm=algorithm, layout=layouts[algorithm], world_size=4, dtype='bfloat16'))


@dataclass(frozen=True)
class CollectiveNode:
    id: int
    call_id: str
    algorithm: str
    requirement: KernelRequirement
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory: int = 0


def contiguous_size(view):
    if not isinstance(view, TensorView):
        raise ValueError('missing tensor view')
    view.validate()
    stride = 1
    for extent, step in reversed(tuple(zip(view.shape, view.stride))):
        if extent > 1 and step != stride:
            raise ValueError('memory node requires contiguous view')
        stride *= extent
    widths = {'bfloat16': 2, 'float32': 4, 'int32': 4, 'int64': 8}
    return math.prod(view.shape) * widths[view.dtype]


@dataclass(frozen=True)
class ProgramTemplate:
    kernels: GraphTemplate
    compiler_identities: tuple[tuple[str, str], ...]
    auxiliary: tuple = ()
    extra_edges: tuple[Edge, ...] = ()
    outputs: tuple[OutputRecipe, ...] = ()

    @property
    def identity(self):
        self.validate()
        return identity(asdict(self))

    def document(self):
        self.validate()
        return dict(format='ember-cpu-binding-program', version=1, identity=self.identity,
            kernels=self.kernels.to_dict(), compiler_identities=self.compiler_identities,
            auxiliary=[dict(kind=type(node).__name__, fields=asdict(node)) for node in self.auxiliary],
            extra_edges=[asdict(e) for e in self.extra_edges], outputs=[asdict(o) for o in self.outputs])

    @classmethod
    def from_document(cls, document):
        if (not isinstance(document, dict) or set(document) != {'format', 'version', 'identity', 'kernels',
                'compiler_identities', 'auxiliary', 'extra_edges', 'outputs'}
                or document['format'] != 'ember-cpu-binding-program' or type(document['version']) is not int
                or document['version'] != 1):
            raise ValueError('unsupported CPU binding program format')
        def view(raw):
            if set(raw) != {'resource', 'offset', 'shape', 'stride', 'dtype'}:
                raise ValueError('invalid tensor view fields')
            return TensorView(raw['resource'], raw['offset'], tuple(raw['shape']), tuple(raw['stride']), raw['dtype'])
        classes = {c.__name__: c for c in (MemsetRecipe, CopyRecipe, EventRecipe, CollectiveNode)}
        try:
            nodes = []
            for raw in document['auxiliary']:
                if set(raw) != {'kind', 'fields'} or raw['kind'] not in classes:
                    raise ValueError('unsupported CPU node kind')
                fields = dict(raw['fields'])
                for key in ('source', 'destination'):
                    if key in fields:
                        fields[key] = view(fields[key])
                if raw['kind'] == 'CollectiveNode':
                    req = fields['requirement']
                    if set(req) != {'key', 'variants', 'attributes', 'compiler_identity'}:
                        raise ValueError('invalid collective kernel requirement')
                    fields['requirement'] = KernelRequirement(req['key'],
                        tuple(KernelVariant(**v) for v in req['variants']),
                        tuple(tuple(p) for p in req['attributes']), req['compiler_identity'])
                    fields['grid'], fields['block'] = tuple(fields['grid']), tuple(fields['block'])
                nodes.append(classes[raw['kind']](**fields))
            outputs = []
            for output in document['outputs']:
                if set(output) != {'name', 'view'}:
                    raise ValueError('invalid output fields')
                outputs.append(OutputRecipe(output['name'], view(output['view'])))
            program = cls(GraphTemplate.from_dict(document['kernels']),
                          tuple(tuple(p) for p in document['compiler_identities']), tuple(nodes),
                          tuple(Edge(**edge) for edge in document['extra_edges']), tuple(outputs))
            program.validate()
        except (TypeError, KeyError, AttributeError) as error:
            raise ValueError('invalid CPU binding program schema') from error
        if program.identity != document['identity']:
            raise ValueError('CPU program content identity mismatch')
        return program

    @property
    def edges(self):
        return self.kernels.edges + self.extra_edges

    def validate(self):
        self.kernels.validate()
        compiler = dict(self.compiler_identities)
        if len(compiler) != len(self.compiler_identities) or set(compiler) != {k.name for k in self.kernels.kernels}:
            raise ValueError('missing or duplicate compiler compatibility')
        for value in compiler.values():
            require_text(value, 'compiler identity')
        ids = {n.id for n in self.kernels.nodes}
        events = {}
        waits = []
        for node in self.auxiliary:
            if type(node.id) is not int or node.id < 0 or node.id in ids:
                raise ValueError('duplicate/invalid auxiliary node id')
            ids.add(node.id)
            if isinstance(node, CollectiveNode):
                require_text(node.call_id, 'collective call id')
                node.requirement.validate()
                expected_abi = collective_abi_identity(node.algorithm)
                symbol = PUSH_SYMBOL if node.algorithm == 'push' else PULL_SYMBOL
                if (len(node.requirement.variants) != self.kernels.world_size
                        or any(v.symbol != symbol or v.abi_sha256 != expected_abi for v in node.requirement.variants)
                        or len(node.grid) != 3 or len(node.block) != 3
                        or any(type(v) is not int or v <= 0 for v in (*node.grid, *node.block))
                        or type(node.shared_memory) is not int or node.shared_memory < 0):
                    raise ValueError('collective ABI/symbol/launch mismatch')
            elif isinstance(node, MemsetRecipe):
                size = contiguous_size(node.destination)
                if (type(node.element_size) is not int or node.element_size not in (1, 2, 4)
                        or size % node.element_size or type(node.value) is not int
                        or not 0 <= node.value < 2**(8*node.element_size)):
                    raise ValueError('invalid memset value/element geometry')
            elif isinstance(node, CopyRecipe):
                if node.source.dtype != node.destination.dtype or contiguous_size(node.source) != contiguous_size(node.destination):
                    raise ValueError('copy changes dtype or extent')
            elif isinstance(node, EventRecipe):
                require_text(node.event, 'logical event')
                if node.action not in ('record', 'wait') or type(node.flags) is not int or node.flags not in (0, 2):
                    raise ValueError('unsupported event action/flags')
                if node.action == 'record':
                    if node.event in events:
                        raise ValueError('multiple event records require an explicit epoch')
                    events[node.event] = node
                else:
                    waits.append(node)
            else:
                raise ValueError('unsupported auxiliary node')
        incoming = dict.fromkeys(ids, 0)
        children = {i: [] for i in ids}
        for edge in self.edges:
            if (not isinstance(edge, Edge) or edge.source not in ids or edge.target not in ids
                    or edge.source == edge.target
                    or any(type(v) is not int or not 0 <= v < 256 for v in (edge.from_port, edge.to_port, edge.type))):
                raise ValueError('invalid full graph dependency')
            incoming[edge.target] += 1
            children[edge.source].append(edge.target)
        ready = [i for i in ids if incoming[i] == 0]
        visited = 0
        while ready:
            current = ready.pop()
            visited += 1
            for child in children[current]:
                incoming[child] -= 1
                if incoming[child] == 0:
                    ready.append(child)
        if visited != len(ids):
            raise ValueError('cyclic full graph')
        for wait in waits:
            record = events.get(wait.event)
            if record is None or record.flags != wait.flags:
                raise ValueError('missing or incompatible event record')
            seen, work = set(), [record.id]
            while work:
                current = work.pop()
                if current not in seen:
                    seen.add(current)
                    work.extend(children[current])
            if wait.id not in seen:
                raise ValueError('event wait must depend on its record')
        names = set()
        for output in self.outputs:
            if not isinstance(output, OutputRecipe):
                raise ValueError('unsupported output metadata')
            require_text(output.name, 'output name')
            if output.name in names:
                raise ValueError('duplicate output name')
            names.add(output.name)
            output.view.validate()
        calls = [n.call_id for n in self.auxiliary if isinstance(n, CollectiveNode)]
        if len(set(calls)) != len(calls) or tuple(calls) != self.kernels.collective_sequence:
            raise ValueError('collective nodes must cover sequence exactly once and in order')
        # Independent nodes could execute in a different collective order.
        by_call = {n.call_id: n.id for n in self.auxiliary if isinstance(n, CollectiveNode)}
        for left, right in zip(calls, calls[1:]):
            seen, work = set(), [by_call[left]]
            while work:
                current = work.pop()
                if current not in seen:
                    seen.add(current)
                    work.extend(children[current])
            if by_call[right] not in seen:
                raise ValueError('collective sequence is not ordered by dependencies')


class BoundProgram:
    """Live plan: providers must remain valid until the backend is drained."""
    def __init__(self, program, catalog, registry, kernels, functions, auxiliary, outputs, collective):
        self.program = program
        self.scope = catalog.scope
        self.catalog, self.registry = catalog, registry
        self.kernels, self.functions = kernels, functions
        self.auxiliary, self.outputs = tuple(auxiliary), tuple(outputs)
        self.collective = collective
        self.collective_identity = collective.sequence_identity if collective is not None else None

    def require_live(self):
        self.catalog.require_live(self.scope)
        self.registry.require_live(self.scope)
        if self.collective is not None:
            if self.collective.sequence_identity != self.collective_identity or self.collective.catalog is not self.catalog:
                raise ValueError('collective recipe or resource provider changed after binding')
            # Revalidate the current registration/communicator before use.
            for recipe in self.collective.recipes:
                self.collective.pack(recipe.call_id)


def bind_program(program, catalog, registry, *, scalars=None, collective=None,
                 sources, source_roots, representative_rank=0):
    """Resolve only explicit fields. Unsupported/missing bytes cannot fall back."""
    program.validate()
    scope = catalog.scope
    catalog.require_live(scope)
    registry.require_live(scope)
    if scope.compatibility != program.kernels.compatibility or scope.world_size != program.kernels.world_size:
        raise ValueError('program compatibility/group mismatch')
    source_roots = tuple(source_roots)
    lineage = validate_sources(sources, source_roots, representative_rank=representative_rank, world_size=scope.world_size)
    template_sources = [s for s in lineage if s.key == 'template']
    if (len(template_sources) != 1 or 'template' not in source_roots
            or template_sources[0].kind != 'public_recipe' or template_sources[0].sha256 != program.identity):
        raise ValueError('source manifest does not identify this template')
    compiler = dict(program.compiler_identities)
    specifications = {s.name: s for s in program.kernels.kernels}
    functions = {}
    variants = {}
    for node in program.kernels.nodes:
        current = registry.resolve(KernelRequirement.from_spec(specifications[node.kernel],
            attributes=node.attributes, compiler_identity=compiler[node.kernel]))
        functions[node.id] = current
        variants[node.kernel] = current.variant
    expected_scalars = {f.source for k in program.kernels.kernels for a in k.arguments
                        for f in a.fields if f.kind == 'scalar'}
    scalars = {} if scalars is None else dict(scalars)
    if set(scalars) != expected_scalars:
        raise ValueError('missing or unconsumed scalar bindings')
    resources = {}
    for spec in program.kernels.kernels:
        for argument in spec.arguments:
            for field in argument.fields:
                if field.kind != 'resource':
                    continue
                info = catalog.resource(field.source)
                scope.require_same(info.scope)
                if not info.initialized:
                    raise ValueError('uninitialized kernel resource')
                resources[field.source] = Resource(info.address, info.nbytes, scope.rank, scope.group, scope.generation)
    kernels = bind(program.kernels, RankBinding(scope.rank, scope.world_size, scope.group,
                   scope.generation, scope.compatibility, resources, scalars, variants))
    if program.kernels.collective_sequence:
        if collective is None:
            raise ValueError('missing collective registration')
        scope.require_same(collective.catalog.scope)
        if collective.catalog is not catalog:
            raise ValueError('collective and compute must share the current resource catalog')
        if tuple(r.call_id for r in collective.recipes) != program.kernels.collective_sequence:
            raise ValueError('collective order mismatch')
        for recipe in collective.recipes:
            collective.pack(recipe.call_id)  # rejects unprepared/closed registrations
    elif collective is not None:
        raise ValueError('unexpected collective provider')
    auxiliary = []
    for node in program.auxiliary:
        if isinstance(node, CollectiveNode):
            recipe = next(r for r in collective.recipes if r.call_id == node.call_id)
            if recipe.algorithm != node.algorithm:
                raise ValueError('collective algorithm differs from node')
            if node.algorithm == 'pull' and (node.grid[1:] != (1, 1) or node.grid[0] > collective.comm.pull_blocks):
                raise ValueError('collective launch exceeds registered semaphore capacity')
            current = registry.resolve(node.requirement)
            functions[node.id] = current
            auxiliary.append(dict(id=node.id, kind='collective', call_id=node.call_id,
                arguments=(collective.pack(node.call_id),), grid=node.grid, block=node.block,
                shared_memory=node.shared_memory, attributes=node.requirement.attributes))
        elif isinstance(node, MemsetRecipe):
            address = catalog.resolve(node.destination, access='write')
            if address % node.element_size:
                raise ValueError('unaligned memset')
            auxiliary.append(dict(id=node.id, kind='memset', destination=address,
                nbytes=contiguous_size(node.destination), element_size=node.element_size, value=node.value))
        elif isinstance(node, CopyRecipe):
            source, target = catalog.resolve(node.source), catalog.resolve(node.destination, access='write')
            size = contiguous_size(node.source)
            if source < target + size and target < source + size:
                raise ValueError('overlapping memcpy requires a different operator')
            auxiliary.append(dict(id=node.id, kind='memcpy', source=source, destination=target, nbytes=size))
        else:
            auxiliary.append(dict(id=node.id, kind='event_'+node.action, event=node.event, flags=node.flags))
    outputs = [dict(name=o.name, address=catalog.resolve(o.view), shape=o.view.shape,
                    stride=o.view.stride, dtype=o.view.dtype, device=scope.device) for o in program.outputs]
    return BoundProgram(program, catalog, registry, kernels, functions, auxiliary, outputs, collective)


class LocalMaterialization:
    """One-shot backend transaction. Backend owns its events/graph/exec handles.

backend.materialize(bound_plan) -> owner; backend.destroy(owner)
backend.rollback() cleans partial work when materialize raises. The backend's
mode ('cpu-test' or 'cuda') is explicitly retained in Ready; a CPU test result
never counts as CUDA instantiation evidence. No CUDA backend is supplied here.
"""
    def __init__(self, plan):
        self.plan, self.state = plan, 'bound'
        self.backend = self.owner = self.mode = None
        self._rollback_pending = False

    def materialize(self, backend):
        if self.state != 'bound':
            raise ValueError('materialization is one-shot')
        self.plan.require_live()
        if getattr(backend, 'mode', None) not in ('cpu-test', 'cuda') or any(
                not callable(getattr(backend, m, None)) for m in ('materialize', 'destroy', 'rollback')):
            raise ValueError('backend must declare mode and transactional operations')
        self.backend, self.mode = backend, backend.mode
        self._rollback_pending = True
        try:
            self.owner = backend.materialize(self.plan)
            if self.owner is None:
                raise ValueError('backend returned no executable owner')
            self.plan.require_live()
            self._rollback_pending = False
            self.state = 'materialized'
        except BaseException as error:
            self.state = 'failed'
            try:
                if self.owner is not None:
                    backend.destroy(self.owner)
                    self.owner = None
                else:
                    backend.rollback()
                self._rollback_pending = False
            except BaseException as cleanup:
                raise BaseExceptionGroup('materialization and rollback failed', [error, cleanup]) from None
            raise
        return self

    def close(self, *, drained=False):
        if self.state == 'closed':
            return
        if self.owner is not None and drained is not True:
            raise ValueError('caller must drain GPU uses before destroy')
        self.state = 'closing'
        if self.owner is not None:
            self.backend.destroy(self.owner)
            self.owner = None
            self._rollback_pending = False
        elif self._rollback_pending:
            self.backend.rollback()
            self._rollback_pending = False
        self.state = 'closed'


def require_group_ready(locals_, *, mode):
    """Coordinator data gate only; transport timeout/abort remains the caller's job."""
    values = tuple(locals_)
    if not values or mode not in ('cpu-test', 'cuda'):
        raise ValueError('missing group or invalid execution mode')
    first = values[0].plan
    scope = first.scope
    if sorted(v.plan.scope.rank for v in values) != list(range(scope.world_size)):
        raise ValueError('not every rank materialized exactly once')
    for value in values:
        value.plan.require_live()
        other = value.plan.scope
        if (value.state not in ('materialized', 'ready') or value.mode != mode
                or (other.world_size, other.group, other.generation, other.compatibility)
                != (scope.world_size, scope.group, scope.generation, scope.compatibility)
                or value.plan.program.identity != first.program.identity
                or value.plan.collective_identity != first.collective_identity):
            raise ValueError('inconsistent or incomplete group materialization')
    for value in values:
        value.state = 'ready'
    return dict(mode=mode, template=first.program.identity, ranks=list(range(scope.world_size)),
                generation=scope.generation, group=scope.group)


def write_shared_program(program, path):
    """Produce only an address-free CPU recipe; never copy archive sidecars."""
    raw = json.dumps(program.document(), indent=2) + '\n'
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(raw)


def read_shared_program(path):
    """Load only the given shared recipe, with no rank-directory fallback."""
    return ProgramTemplate.from_document(json.loads(Path(path).read_text(encoding='utf-8')))
