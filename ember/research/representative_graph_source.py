"""Strict CPU-only structure source for one representative Foundry .cugraph v2.

This never returns captured arguments, pointers, binary hashes, output tensors,
allocator events or generator state.  It does not construct a local CUDA graph.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from ember.bindings.owner_validation import prepared_descriptor


_HEADER = struct.Struct('<8s8I24s')
_SECTION = struct.Struct('<IIQQ')
_NODE_SIZE = 168
_EDGE = struct.Struct('<IIBBBB')
_REQUIRED_LOCAL = (
    'kernel function: current module, symbol, ABI, binary identity and lease',
    'kernel arguments: typed current resource/scalar values and ABI layout',
    'memset/memcpy: current pointers and complete geometry',
    'events: current graph-owned handles and flags',
    'outputs: current tensor metadata in Foundry output ABI',
    'allocator/VMM: current region layout and replay/ownership contract',
    'generators: current rank state, seed, increment and registration order',
    'collectives/attention: current communicator, plan and workspace leases',
)


@dataclass(frozen=True)
class StructureNode:
    id: int
    kind: int
    # Layout is the fixed Foundry v2 BinKernelNode. No captured function identity.
    launch: tuple[int, ...] = ()
    function_attributes: tuple[int, ...] = ()
    node_attributes: bytes = b''
    extension_attributes: tuple[int, ...] = ()


@dataclass(frozen=True)
class StructureEdge:
    source: int
    target: int
    from_port: int
    to_port: int
    edge_type: int


@dataclass(frozen=True)
class RepresentativeGraphStructure:
    source_sha256: str
    nodes: tuple[StructureNode, ...]
    edges: tuple[StructureEdge, ...]
    common_attributes: bytes
    requires_local: tuple[str, ...] = _REQUIRED_LOCAL

    @property
    @prepared_descriptor
    def structural_sha256(self) -> str:
        payload = dict(nodes=[(n.id, n.kind, n.launch, n.function_attributes,
                               n.node_attributes.hex(), n.extension_attributes)
                              for n in self.nodes],
                       edges=[(e.source, e.target, e.from_port, e.to_port, e.edge_type)
                              for e in self.edges], common_attributes=self.common_attributes.hex())
        return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()

    def summary(self) -> dict:
        """Address-free summary; the detailed nodes/edges remain available."""
        return dict(format='foundry-representative-structure', version=1,
                    source_sha256=self.source_sha256,
                    structural_sha256=self.structural_sha256, node_count=len(self.nodes),
                    edge_count=len(self.edges), node_types=dict(sorted(Counter(
                        n.kind for n in self.nodes).items())),
                    pdl_edge_count=sum((e.from_port, e.to_port, e.edge_type) != (0, 0, 0)
                                       for e in self.edges),
                    requires_local=list(self.requires_local))


def _fail(reason: str):
    raise ValueError(f'ineligible representative graph: {reason}')


def _section(raw: bytes, directory: tuple[tuple[int, int], ...], index: int) -> bytes:
    start, size = directory[index]
    return raw[start:start + size]


def read_representative_graph(path: str | Path, *, representative_rank: int,
                              source_bytes: bytes | None = None) -> RepresentativeGraphStructure:
    """Read exactly one explicitly supplied representative-rank binary file.

    `representative_rank` is a provenance guard when the file lives in a
    `rank_N` directory. The caller must separately authenticate its source.
    """
    if type(representative_rank) is not int or representative_rank < 0:
        _fail('invalid representative rank')
    source = Path(path)
    if source.suffix != '.cugraph' or not source.is_file():
        _fail('explicit .cugraph file required')
    source = source.resolve(strict=True)
    if source.parent.name.startswith('rank_'):
        try:
            directory_rank = int(source.parent.name[5:])
        except ValueError:
            _fail('invalid rank directory')
        if directory_rank != representative_rank:
            _fail('wrong representative rank directory')
    # A prefetch producer may supply the exact authenticated immutable snapshot.
    # Path/rank provenance checks still apply; authentication belongs to caller.
    if source_bytes is not None and type(source_bytes) is not bytes:
        _fail('source snapshot must be immutable bytes')
    raw = source.read_bytes() if source_bytes is None else source_bytes
    if len(raw) < 328:
        _fail('truncated header or section directory')
    magic, version, flags, count, edge_count, generator_count, sections, string_count, missing_attrs, reserved = _HEADER.unpack_from(raw)
    if magic != b'CUGRAPH\0' or version != 2 or sections != 11 or reserved != bytes(24):
        _fail('unsupported Foundry binary version/header')
    if flags & ~0x3f or not flags & 0x20 or missing_attrs:
        _fail('unknown flags or incomplete kernel attributes')
    if count == 0:
        _fail('empty graph')
    directory = []
    cursor = 328
    for index in range(11):
        kind, pad, start, size = _SECTION.unpack_from(raw, 64 + index * 24)
        if kind != index or pad or start != cursor or start % 8 or size > len(raw) - start:
            _fail('invalid section directory/range/order')
        directory.append((start, size))
        cursor = (start + size + 7) & ~7
        if cursor > len(raw) or any(raw[start + size:cursor]):
            _fail('truncated or nonzero section padding')
    if cursor != len(raw):
        _fail('unaccounted trailing bytes')
    directory = tuple(directory)
    lengths = [size for _, size in directory]
    if (lengths[1] != count * _NODE_SIZE or lengths[2] != edge_count * _EDGE.size
            or lengths[3] % 8 or lengths[7] != generator_count * 24
            or lengths[6] != (52 if flags & 1 else 0)):
        _fail('section length/count mismatch')
    for flag, index in ((2, 2), (4, 8), (8, 9), (16, 7)):
        if bool(flags & flag) != bool(lengths[index]):
            _fail('section presence/flag mismatch')
    if count > 1 and not edge_count:
        _fail('multi-node graph has no recorded dependencies')
    strings = _section(raw, directory, 0)
    if strings.count(b'\0') != string_count or (strings and strings[-1] != 0):
        _fail('string table count/termination mismatch')
    for index in (8, 9):
        if lengths[index]:
            try:
                value = json.loads(_section(raw, directory, index))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f'ineligible representative graph: invalid metadata JSON section {index}') from error
            if not isinstance(value, dict):
                _fail('metadata JSON is not an object')

    nodes = []
    ids = set()
    table = _section(raw, directory, 1)
    for offset in range(0, len(table), _NODE_SIZE):
        identity, kind = struct.unpack_from('<IB', table, offset)
        if kind > 5 or identity in ids or any(table[offset + 5:offset + 8]):
            _fail('invalid node ID/type/padding')
        ids.add(identity)
        if kind == 0:
            launch = struct.unpack_from('<7I', table, offset + 8)
            if any(v == 0 for v in launch[:6]):
                _fail('zero kernel launch dimension')
            name_start, name_size = struct.unpack_from('<II', table, offset + 44)
            if (not name_size or name_start + name_size >= len(strings)
                    or strings[name_start + name_size] != 0
                    or not strings[name_start:name_start + name_size]):
                _fail('invalid kernel symbol string range')
            function_attrs = struct.unpack_from('<6i', table, offset + 52)
            kna_flags = struct.unpack_from('<I', table, offset + 76)[0]
            ext = tuple(table[offset + 144:offset + 148])
            if (kna_flags & ~0x1ff or ext[0] & ~0x3 or ext[3]
                    or not ext[0] & 1 and ext[1]
                    or not ext[0] & 2 and ext[2]
                    or any(table[offset + 148:offset + 168])):
                _fail('unknown kernel node attribute/extension')
            param_offset, param_count, extra_offset, extra_size = struct.unpack_from('<4I', table, offset + 128)
            if param_offset % 8 or param_offset + param_count * 8 > lengths[3]:
                _fail('kernel parameter index out of range')
            if extra_offset == 0xffffffff:
                if extra_size:
                    _fail('inconsistent extra argument sentinel')
            elif extra_offset + extra_size > lengths[5]:
                _fail('extra argument range out of bounds')
            for j in range(param_count):
                data_offset, data_size = struct.unpack_from('<II', raw, directory[3][0] + param_offset + j * 8)
                if data_offset + data_size > lengths[4]:
                    _fail('parameter bytes out of bounds')
            nodes.append(StructureNode(identity, kind, launch, function_attrs,
                                       table[offset + 76:offset + 128], ext[:3]))
        else:
            payload_end = {1: 56, 2: 160, 3: 16, 4: 16, 5: 8}[kind]
            if any(table[offset + payload_end:offset + 168]):
                _fail('nonzero unused node data')
            nodes.append(StructureNode(identity, kind))

    common = _section(raw, directory, 6)
    if common and struct.unpack_from('<I', common)[0] & ~0x1ff:
        _fail('unknown common kernel attribute')
    edges = []
    incoming = dict.fromkeys(ids, 0)
    children = {key: [] for key in ids}
    seen_edges = set()
    for edge in _EDGE.iter_unpack(_section(raw, directory, 2)):
        source_id, target_id, from_port, to_port, edge_type, pad = edge
        if (source_id not in ids or target_id not in ids or source_id == target_id
                or pad or edge in seen_edges):
            _fail('invalid dependency endpoint/padding/duplicate')
        # The qualified Foundry path stores these as CUgraphEdgeData bytes.
        # Only observed/default programmatic edge encodings are qualified here.
        if (from_port, to_port, edge_type) not in ((0, 0, 0), (1, 0, 1)):
            _fail('unsupported PDL edge ports/type')
        seen_edges.add(edge)
        edges.append(StructureEdge(source_id, target_id, from_port, to_port, edge_type))
        incoming[target_id] += 1
        children[source_id].append(target_id)
    ready = deque(node for node, degree in incoming.items() if not degree)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        for child in children[node]:
            incoming[child] -= 1
            if not incoming[child]:
                ready.append(child)
    if visited != count:
        _fail('cyclic dependencies')
    return RepresentativeGraphStructure(hashlib.sha256(raw).hexdigest(), tuple(nodes),
                                        tuple(edges), common)
