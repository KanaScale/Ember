"""Declarative cross-rank kernel graphs, independent of CUDA and capture archives.

Schemas are supplied by the operator owner, never inferred from pointer-looking
bytes. This first version handles kernel nodes only. Local CUDA handles and
memory lifetimes remain the backend/framework's responsibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Field:
    offset: int
    size: int
    kind: str  # resource, scalar, constant, padding
    source: str | int = ''
    owner: int | str = 'self'
    resource_offset: int = 0
    extent: int = 0
    signed: bool = False


@dataclass(frozen=True)
class Argument:
    size: int
    fields: tuple[Field, ...]

    def validate(self):
        if type(self.size) is not int or self.size <= 0:
            raise ValueError('invalid ABI argument size')
        cursor = 0
        for f in sorted(self.fields, key=lambda f: f.offset):
            if type(f.offset) is not int or type(f.size) is not int or f.offset != cursor or f.size <= 0:
                raise ValueError('ABI fields overlap or leave undeclared bytes')
            cursor += f.size
            if f.kind not in ('resource', 'scalar', 'constant', 'padding'):
                raise ValueError('opaque or unknown ABI field')
            if f.kind == 'resource':
                if (f.size != 8 or f.signed or type(f.extent) is not int or f.extent <= 0
                        or type(f.resource_offset) is not int or f.resource_offset < 0):
                    raise ValueError('resource requires an explicit 64-bit pointer and positive extent')
            if f.kind in ('resource', 'scalar') and (not isinstance(f.source, str) or not f.source):
                raise ValueError('binding source must be named')
            if f.kind == 'constant' and type(f.source) is not int:
                raise ValueError('constant must be an integer declared by the ABI owner')
        if cursor != self.size:
            raise ValueError('ABI fields do not cover argument')


@dataclass(frozen=True)
class KernelVariant:
    binary_sha256: str
    symbol: str
    abi_sha256: str


@dataclass(frozen=True)
class KernelSpec:
    name: str
    arguments: tuple[Argument, ...]
    # One allowed implementation per rank; binary differences are explicit.
    variants: tuple[KernelVariant, ...]

    @property
    def abi_sha256(self):
        return digest([asdict(a) for a in self.arguments])


@dataclass(frozen=True)
class KernelNode:
    id: int
    kernel: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory: int = 0
    # Backend must apply or reject every attribute, never silently drop it.
    attributes: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    from_port: int = 0
    to_port: int = 0
    type: int = 0


@dataclass(frozen=True)
class GraphTemplate:
    name: str
    world_size: int
    compatibility: str  # exact application/runtime compatibility identity
    kernels: tuple[KernelSpec, ...]
    nodes: tuple[KernelNode, ...]
    edges: tuple[Edge, ...]
    collective_sequence: tuple[str, ...] = ()

    @property
    def identity(self):
        return digest(asdict(self))

    def to_dict(self):
        self.validate()
        return dict(format_version=1, identity=self.identity, template=asdict(self))

    @classmethod
    def from_dict(cls, document):
        if set(document) != {'format_version', 'identity', 'template'} or document['format_version'] != 1:
            raise ValueError('unsupported template format')
        if digest(document['template']) != document['identity']:
            raise ValueError('template content identity mismatch')
        data = dict(document['template'])
        data['kernels'] = tuple(KernelSpec(k['name'],
            tuple(Argument(a['size'], tuple(Field(**f) for f in a['fields'])) for a in k['arguments']),
            tuple(KernelVariant(**v) for v in k['variants'])) for k in data['kernels'])
        data['nodes'] = tuple(KernelNode(**{**n, 'grid': tuple(n['grid']), 'block': tuple(n['block']),
                                          'attributes': tuple(tuple(a) for a in n['attributes'])})
                              for n in data['nodes'])
        data['edges'] = tuple(Edge(**e) for e in data['edges'])
        data['collective_sequence'] = tuple(data['collective_sequence'])
        template = cls(**data)
        template.validate()
        if template.identity != document['identity']:
            raise ValueError('template content identity mismatch')
        return template

    def validate(self):
        if type(self.world_size) is not int or self.world_size < 1 or not self.name or not self.compatibility:
            raise ValueError('missing graph/group compatibility')
        specs = {k.name: k for k in self.kernels}
        if not specs or len(specs) != len(self.kernels):
            raise ValueError('duplicate or missing kernel specs')
        for spec in self.kernels:
            for argument in spec.arguments:
                argument.validate()
                for field in argument.fields:
                    if field.kind == 'resource' and field.owner != 'self':
                        if type(field.owner) is not int or not 0 <= field.owner < self.world_size:
                            raise ValueError('resource owner outside group')
            if len(spec.variants) != self.world_size:
                raise ValueError('kernel variants must cover every rank')
            for variant in spec.variants:
                if (len(variant.binary_sha256) != 64 or any(c not in '0123456789abcdef' for c in variant.binary_sha256)
                        or not variant.symbol or variant.abi_sha256 != spec.abi_sha256):
                    raise ValueError('kernel binary identity or ABI mismatch')
        ids = {n.id for n in self.nodes}
        if not ids or len(ids) != len(self.nodes) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError('duplicate or invalid node IDs')
        for node in self.nodes:
            if node.kernel not in specs or len(node.grid) != 3 or len(node.block) != 3:
                raise ValueError('invalid node kernel/launch dimensions')
            if any(type(v) is not int or v <= 0 for v in (*node.grid, *node.block)):
                raise ValueError('invalid launch dimension')
            if type(node.shared_memory) is not int or node.shared_memory < 0:
                raise ValueError('invalid shared memory size')
            if len(dict(node.attributes)) != len(node.attributes):
                raise ValueError('duplicate launch attribute')
        incoming = {i: 0 for i in ids}
        successors = {i: [] for i in ids}
        for edge in self.edges:
            if edge.source not in ids or edge.target not in ids or edge.source == edge.target:
                raise ValueError('invalid dependency endpoint')
            if any(type(v) is not int or not 0 <= v < 256 for v in (edge.from_port, edge.to_port, edge.type)):
                raise ValueError('invalid dependency metadata')
            incoming[edge.target] += 1
            successors[edge.source].append(edge.target)
        ready = [i for i, n in incoming.items() if n == 0]
        visited = 0
        while ready:
            source = ready.pop()
            visited += 1
            for target in successors[source]:
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
        if visited != len(ids):
            raise ValueError('cyclic graph')


@dataclass(frozen=True)
class Resource:
    address: int
    nbytes: int
    owner: int
    group: str
    generation: str


@dataclass(frozen=True)
class RankBinding:
    rank: int
    world_size: int
    group: str
    generation: str  # fresh resource-lifetime identity, not a saved IPC handle
    compatibility: str
    resources: dict[str, Resource]
    scalars: dict[str, int]
    kernels: dict[str, KernelVariant]


@dataclass(frozen=True)
class BoundKernel:
    node: KernelNode
    variant: KernelVariant
    arguments: tuple[bytes, ...]


@dataclass(frozen=True)
class BoundGraph:
    template_identity: str
    rank: int
    world_size: int
    group: str
    generation: str
    nodes: tuple[BoundKernel, ...]
    edges: tuple[Edge, ...]
    collective_sequence: tuple[str, ...]


def bind(template: GraphTemplate, binding: RankBinding) -> BoundGraph:
    """Resolve typed references before any CUDA node creation; no archive reads."""
    template.validate()
    if (type(binding.rank) is not int or type(binding.world_size) is not int or binding.world_size != template.world_size
            or not 0 <= binding.rank < template.world_size or not binding.group or not binding.generation
            or binding.compatibility != template.compatibility):
        raise ValueError('rank/group/runtime compatibility mismatch')
    specs = {k.name: k for k in template.kernels}
    nodes = []
    for node in template.nodes:
        spec = specs[node.kernel]
        variant = binding.kernels.get(spec.name)
        if variant != spec.variants[binding.rank]:
            raise ValueError(f'kernel variant mismatch: {spec.name}')
        arguments = []
        for argument in spec.arguments:
            blob = bytearray(argument.size)
            for field in argument.fields:
                if field.kind == 'resource':
                    resource = binding.resources.get(field.source)
                    owner = binding.rank if field.owner == 'self' else field.owner
                    if (resource is None or type(resource.owner) is not int or resource.owner != owner or resource.group != binding.group
                            or resource.generation != binding.generation):
                        raise ValueError(f'missing resource or owner/lifetime mismatch: {field.source}')
                    if (type(resource.address) is not int or resource.address <= 0
                            or type(resource.nbytes) is not int or resource.nbytes <= 0
                            or resource.address + resource.nbytes > 2**64
                            or field.resource_offset + field.extent > resource.nbytes):
                        raise ValueError(f'resource range mismatch: {field.source}')
                    value = resource.address + field.resource_offset
                elif field.kind == 'scalar':
                    if field.source not in binding.scalars:
                        raise ValueError(f'missing scalar: {field.source}')
                    value = binding.scalars[field.source]
                else:
                    value = 0 if field.kind == 'padding' else field.source
                if type(value) is not int:
                    raise ValueError('scalar is not an integer')
                try:
                    blob[field.offset:field.offset + field.size] = value.to_bytes(field.size, 'little', signed=field.signed)
                except OverflowError as error:
                    raise ValueError('scalar does not fit declared ABI') from error
            arguments.append(bytes(blob))
        nodes.append(BoundKernel(node, variant, tuple(arguments)))
    return BoundGraph(template.identity, binding.rank, binding.world_size, binding.group,
                      binding.generation, tuple(nodes), template.edges, template.collective_sequence)


@dataclass(frozen=True)
class DistributedGraphPlan:
    template: GraphTemplate
    group: str
    generation: str

    def validate_ready(self, graphs: list[BoundGraph]):
        """Coordinator gate; caller must gather only after local materialization.

        This checks a complete group, not network liveness or CUDA success.
        Any transport/materialization failure must abort the surrounding group.
        """
        self.template.validate()
        if sorted(g.rank for g in graphs) != list(range(self.template.world_size)):
            raise ValueError('not every rank is ready exactly once')
        for graph in graphs:
            if (graph.template_identity != self.template.identity or graph.group != self.group
                    or graph.generation != self.generation or graph.world_size != self.template.world_size
                    or graph.collective_sequence != self.template.collective_sequence
                    or graph.edges != self.template.edges
                    or tuple(n.node for n in graph.nodes) != self.template.nodes):
                raise ValueError('inconsistent distributed graph plan')
