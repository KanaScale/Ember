"""CPU-only producer for a *current* single-graph Foundry v2 section set.

The input is a parsed representative *structure*, not a rank archive.  This
module never reads graph files or calls Foundry/CUDA.  A native strict-entry
consumer and genuine graph-63 providers are separate, unimplemented work.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import deque
import json
import math
import struct

from ember.bindings.binding_identity import BindingScope, require_hash, require_text
from .binding_pipeline import collective_abi_identity
from ember.bindings.collective_binding import PUSH_SYMBOL, PULL_SYMBOL
from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.bindings.gemm_calls import TensorView
from .graph_template import Argument, digest
from .graph63_attention_packet import (
    CurrentGraph63AttentionPacket, Graph63PacketLibrary, PACKET_BYTES,
)
from .graph62_attention_packet import (
    CurrentGraph62AttentionPacket, Graph62PacketLibrary,
)
from .kernel_registry import KernelRegistry, KernelRequirement
from .representative_graph_source import RepresentativeGraphStructure
from ember.resources.resource_manifest import ResourceCatalog
from .push_group_ready import PushGroupReady
from .graph63_distributed_push import DistributedPushReady


QUALIFIED_V2_HEADER_SHA256 = 'ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341'
QUALIFIED_V2_SO_SHA256 = '49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310'
CANDIDATE_V2_NATIVE_SO_SHA256 = '8959aa20e1055de41ff1ec9e2a2bfb7d694525054374b50542b65cf98fae5aac'
CURRENT_LOOKUP_V2_NATIVE_SO_SHA256 = '9be6d3a06d5a11ef6e6db8a6fdd7d816527a54f43c3df365e1f48318a88d7fd9'
CURRENT_OWNER_DEDUPED_SO_SHA256 = 'f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f'
CURRENT_MEMSET_SO_SHA256 = '804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8'
ALLOWED_V2_SO_SHA256 = frozenset((QUALIFIED_V2_SO_SHA256,
                                   CANDIDATE_V2_NATIVE_SO_SHA256,
                                   CURRENT_LOOKUP_V2_NATIVE_SO_SHA256,
                                   CURRENT_OWNER_DEDUPED_SO_SHA256,
                                   CURRENT_MEMSET_SO_SHA256))
# One fixed FlashInfer 0.7.4 FA2 paged-prefill C++ parameter object. The
# current JIT registrar must attest this contract before it can register a
# function variant with this ABI; a packet alone never supplies a function.
GRAPH63_ATTENTION_ABI_SHA256 = digest([{
    'operator': 'flashinfer-fa2-paged-prefill', 'version': '0.7.4',
    'parameter_bytes': PACKET_BYTES, 'parameter_mode': 'params',
}])
_HEADER = struct.Struct('<8s8I24s')
_DIRECTORY = struct.Struct('<IIQQ')
_EDGE = struct.Struct('<IIBBBB')
_UINT64 = 2**64
_UINT32 = 2**32


def _integer(value, name, limit=_UINT64):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError(f'invalid {name}')
    return value


def _owner(value, name, scope):
    """Require an epoch-aware lease; holding an arbitrary object is insufficient."""
    if value is None or not callable(getattr(value, 'require_live', None)):
        raise ValueError(f'missing live {name} owner lease')
    scope.require_same(getattr(value, 'scope', None))
    if value.require_live(scope) is not None:
        raise ValueError(f'invalid {name} owner live receipt')


@dataclass(frozen=True)
class CurrentKernelNode:
    node_id: int
    requirement: KernelRequirement
    current_binary: bytes
    arguments: tuple[Argument, ...]
    scalars: tuple[tuple[str, int], ...]
    packing: str = 'params'  # params or extra; no opaque captured buffer input
    parameter_spans: tuple[tuple[int, int], ...] = ()  # extra mode ABI descriptors
    current_launch: tuple[int, ...] = ()
    current_function_attributes: tuple[int, ...] = ()


def current_capture_abi_identity(mode: str, layout: tuple) -> str:
    """Current compiler parameter layout, without importing old argument bytes."""
    if (mode not in ('params', 'extra') or not isinstance(layout, tuple)
            or not layout):
        raise ValueError('invalid current capture ABI layout')
    if mode == 'params':
        if any(type(size) is not int or size <= 0 for size in layout):
            raise ValueError('invalid current capture ABI sizes')
    elif any(not isinstance(span, tuple) or len(span) != 2
             or type(span[0]) is not int or span[0] < 0
             or type(span[1]) is not int or span[1] <= 0
             for span in layout):
        raise ValueError('invalid current capture ABI spans')
    return digest([{'source': 'current-operator-capture',
                    'mode': mode, 'layout': list(layout)}])


@dataclass(frozen=True)
class CurrentCapturedKernelNode:
    """Live operator-level lowering; raw bytes are owned by the current capture."""
    node_id: int
    requirement: KernelRequirement
    current_binary: bytes
    current_arguments: tuple[bytes, ...]
    current_extra: bytes
    parameter_spans: tuple[tuple[int, int], ...]
    capture_owner: object
    current_launch: tuple[int, ...]
    current_function_attributes: tuple[int, ...]


@dataclass(frozen=True)
class CurrentRegisteredPullNode(CurrentCapturedKernelNode):
    """Current pull ABI with a retained Framework peer-registration owner."""
    registration_owner: object
    template_identity: str


@dataclass(frozen=True)
class CurrentAttentionNode:
    """Fixed current FlashInfer packet plus an independently registered function."""

    node_id: int
    requirement: KernelRequirement
    current_binary: bytes
    packet: CurrentGraph63AttentionPacket
    current_launch: tuple[int, ...]
    current_function_attributes: tuple[int, ...]


@dataclass(frozen=True)
class PushCallNodeSpec:
    """Independent semantic node-to-call declaration, never archive bytes."""
    node_id: int
    sequence: int
    call_id: str


@dataclass(frozen=True)
class CurrentPushNode:
    """The sole peer-byte exception: bytes can only come from a live group gate."""
    node_id: int
    requirement: KernelRequirement
    current_binary: bytes
    gate: PushGroupReady
    sequence: int
    call_id: str
    scope: BindingScope
    current_launch: tuple[int, ...]
    current_function_attributes: tuple[int, ...]


@dataclass(frozen=True)
class CurrentEventNode:
    node_id: int
    event_id: int
    flags: int
    scope: BindingScope
    owner: object


@dataclass(frozen=True)
class CurrentMemsetNode:
    """Current rank storage and complete CUDA memset geometry for one node."""
    node_id: int
    resource: str
    offset: int
    element_size: int
    width: int
    height: int
    pitch: int
    value: int
    scope: BindingScope
    owner: object


@dataclass(frozen=True)
class CurrentGenerator:
    state_id: int
    seed: int
    wholegraph_increment: int
    scope: BindingScope
    owner: object


@dataclass(frozen=True)
class CurrentAllocator:
    """Current VMM cursor attestation. Only no-event graph 63 is supported."""
    region_base: int
    region_nbytes: int
    cursor: int
    start_base_addr: int
    events: tuple
    scope: BindingScope
    owner: object


@dataclass(frozen=True)
class CurrentOutput:
    view: TensorView
    dtype_enum: int
    device_type: int
    requires_grad: bool
    numel: int
    element_size: int
    scope: BindingScope
    owner: object


@dataclass(frozen=True)
class ValidatedCurrentV2Sections:
    """An in-memory section owner, never an executable or rank archive input."""
    scope: BindingScope
    structural_sha256: str
    sections: tuple[bytes, ...]
    header: bytes
    catalog: ResourceCatalog
    registry: KernelRegistry
    output_owner: object
    allocator_owner: object
    generator_owners: tuple[object, ...]
    event_owners: tuple[object, ...]
    function_owners: tuple[object, ...]
    push_sources: tuple[tuple[PushGroupReady | DistributedPushReady, int, int, str, bytes], ...]
    attention_sources: tuple[tuple[CurrentGraph63AttentionPacket, bytes], ...] = ()
    captured_sources: tuple[tuple[CurrentCapturedKernelNode, tuple[bytes, ...]], ...] = ()
    current_functions: tuple[tuple[int, int, str, str, object, object, object], ...] = ()
    memset_owners: tuple[object, ...] = ()
    memset_sources: tuple[tuple[CurrentMemsetNode, tuple, object], ...] = ()

    def require_live(self):
        self.catalog.require_live(self.scope)
        self.registry.require_live(self.scope)
        for name, owners in (('output', (self.output_owner,)),
                             ('allocator', (self.allocator_owner,)),
                             ('generator', self.generator_owners),
                             ('event', self.event_owners),
                             ('memset', self.memset_owners),
                             ('function', self.function_owners)):
            for owner in owners:
                _owner(owner, name, self.scope)
        for gate, rank, sequence, call_id, packed in self.push_sources:
            self.scope.require_same(gate.current_scope(rank))
            if gate.current_packed(rank, sequence, call_id) != packed:
                raise ValueError('current push bytes changed after section production')
        for packet, packed in self.attention_sources:
            packet.require_live()
            if packet.blob != packed:
                raise ValueError('current attention packet changed after section production')
        for node, packed in self.captured_sources:
            _owner(node.capture_owner, 'operator capture', self.scope)
            current = (node.current_arguments if node.current_arguments
                       else (node.current_extra,))
            if current != packed:
                raise ValueError('current operator capture bytes changed after section production')
        for node, fields, owner in self.memset_sources:
            current = (node.resource, node.offset, node.element_size,
                       node.width, node.height, node.pitch, node.value)
            if node.owner is not owner or current != fields:
                raise ValueError('current memset provider changed after section production')
        for node_id, crc64, symbol, sha256, function, owner, requirement in self.current_functions:
            current = self.registry.resolve(requirement)
            if (current.function != function or current.owner is not owner
                    or current.variant.symbol != symbol
                    or current.variant.binary_sha256 != sha256):
                raise ValueError(f'current CUDA function changed at node {node_id}')
            _owner(owner, 'function', self.scope)

    def native_function_records(self):
        """Return pinned node/function records for the strict native builder.

        A fake or opaque Python function object is valid for CPU section tests,
        but cannot cross the native CUDA boundary.
        """
        self.require_live()
        result = []
        for node_id, crc64, symbol, sha256, function, owner, _ in self.current_functions:
            if type(function) is not int or function <= 0:
                raise ValueError(f'current CUDA function is not a native handle at node {node_id}')
            library_kernel = getattr(owner, 'library_kernel', False)
            if type(library_kernel) is not bool:
                raise ValueError(f'invalid current CUDA function kind at node {node_id}')
            result.append((node_id, crc64, symbol, sha256, function,
                           library_kernel, owner))
        if len(result) != sum(node[4] == 0 for node in
                              (self.sections[1][i:i + 168]
                               for i in range(0, len(self.sections[1]), 168))):
            raise ValueError('current CUDA function coverage differs from kernel nodes')
        return tuple(result)

    def native_hashes(self):
        """Dense current CRC64 array aligned to the validated node table."""
        records = {node_id: crc64 for node_id, crc64, *_ in
                   self.native_function_records()}
        node_table = self.sections[1]
        if len(node_table) % 168:
            raise ValueError('invalid current node table length')
        hashes = []
        for offset in range(0, len(node_table), 168):
            node_id = struct.unpack_from('<I', node_table, offset)[0]
            kind = node_table[offset + 4]
            if kind == 0:
                if node_id not in records:
                    raise ValueError(f'missing current hash at node {node_id}')
                hashes.append(records.pop(node_id))
            else:
                hashes.append(0)
        if records:
            raise ValueError('current function records exceed graph kernels')
        return tuple(hashes)

    def native_payload(self):
        """Owned in-memory v2 image, per-node hashes, and current functions.

        The consumer must keep this ValidatedCurrentV2Sections owner alive and
        call require_live again immediately before native construction/replay.
        """
        records = self.native_function_records()
        hashes = self.native_hashes()
        image = self.to_binary_for_cpu_test()
        self.require_live()
        return image, hashes, records

    def to_binary_for_cpu_test(self):
        """Serialize only for parser round-trip tests; never a LOAD path."""
        self.require_live()
        offset = 64 + 11 * 24
        directory, body = bytearray(), bytearray()
        for index, part in enumerate(self.sections):
            directory += _DIRECTORY.pack(index, 0, offset, len(part))
            body += part
            pad = (-len(part)) % 8
            body += bytes(pad)
            offset += len(part) + pad
        return self.header + bytes(directory) + bytes(body)


@dataclass(frozen=True)
class CurrentV2SingleGraph:
    structure: RepresentativeGraphStructure
    structural_sha256: str
    scope: BindingScope
    catalog: ResourceCatalog
    registry: KernelRegistry
    kernels: tuple[CurrentKernelNode | CurrentCapturedKernelNode | CurrentAttentionNode | CurrentPushNode, ...]
    events: tuple[CurrentEventNode, ...]
    output: CurrentOutput
    generators: tuple[CurrentGenerator, ...]
    allocator: CurrentAllocator
    topology_key: str
    required_output_view: TensorView
    required_push_nodes: tuple[PushCallNodeSpec, ...] = ()
    memsets: tuple[CurrentMemsetNode, ...] = ()
    header_sha256: str = QUALIFIED_V2_HEADER_SHA256
    so_sha256: str = QUALIFIED_V2_SO_SHA256
    schema_version: int = 1
    expected_generator_count: int = 1  # graph 63 qualification; zero requires explicit declaration

    def produce(self) -> ValidatedCurrentV2Sections:
        """Fail before emitting any bytes if a current field is absent/mismatched."""
        if (type(self.schema_version) is not int or self.schema_version != 1
                or self.header_sha256 != QUALIFIED_V2_HEADER_SHA256
                or self.so_sha256 not in ALLOWED_V2_SO_SHA256):
            raise ValueError('unsupported producer or qualified Foundry v2 identity')
        if (type(self.expected_generator_count) is not int or self.expected_generator_count < 0
                or not isinstance(self.generators, tuple) or len(self.generators) != self.expected_generator_count):
            raise ValueError('missing or unconsumed current generator provider')
        if not isinstance(self.structure, RepresentativeGraphStructure):
            raise ValueError('representative v2 structure required')
        require_hash(self.structure.source_sha256, 'representative source identity')
        require_hash(self.structural_sha256, 'structural identity')
        if self.structure.structural_sha256 != self.structural_sha256:
            raise ValueError('representative structural identity mismatch')
        self.scope.validate()
        if not isinstance(self.catalog, ResourceCatalog) or not isinstance(self.registry, KernelRegistry):
            raise ValueError('current catalog and kernel registry required')
        self.catalog.require_live(self.scope)
        self.registry.require_live(self.scope)
        require_text(self.topology_key, 'topology key')
        if '\0' in self.topology_key or len(self.topology_key.encode()) >= _UINT32:
            raise ValueError('invalid topology key')
        nodes = self.structure.nodes
        if not nodes or len({n.id for n in nodes}) != len(nodes):
            raise ValueError('empty or duplicate representative nodes')
        if any(type(n.id) is not int or not 0 <= n.id < _UINT32 for n in nodes):
            raise ValueError('invalid node identity')
        kernels = _index(self.kernels, (CurrentKernelNode, CurrentCapturedKernelNode,
                                        CurrentAttentionNode, CurrentPushNode), 'kernel')
        events = _index(self.events, CurrentEventNode, 'event')
        memsets = _index(self.memsets, CurrentMemsetNode, 'memset')
        required_kernels = {n.id for n in nodes if n.kind == 0}
        required_events = {n.id for n in nodes if n.kind in (3, 4)}
        required_memsets = {n.id for n in nodes if n.kind == 1}
        if (set(kernels) != required_kernels or set(events) != required_events
                or set(memsets) != required_memsets):
            raise ValueError('missing or unconsumed current node provider')
        if not isinstance(self.required_push_nodes, tuple):
            raise ValueError('explicit push node mapping required')
        push_specs = _index(self.required_push_nodes, PushCallNodeSpec, 'push mapping')
        push_bindings = {node_id: value for node_id, value in kernels.items()
                         if isinstance(value, CurrentPushNode)}
        if set(push_specs) != set(push_bindings):
            raise ValueError('push node mapping differs from current push providers')
        sequences, calls = set(), set()
        for node_id, spec in push_specs.items():
            if (type(spec.sequence) is not int or not 0 <= spec.sequence < 129
                    or not isinstance(spec.call_id, str) or not spec.call_id
                    or spec.sequence in sequences or spec.call_id in calls):
                raise ValueError('invalid or duplicate push call mapping')
            sequences.add(spec.sequence)
            calls.add(spec.call_id)
            bound = push_bindings[node_id]
            if (bound.sequence, bound.call_id) != (spec.sequence, spec.call_id):
                raise ValueError('push node/call/sequence mismatch')
        if sequences and sequences != set(range(len(sequences))):
            raise ValueError('noncontiguous push node sequence')
        if sequences:
            by_sequence = {spec.sequence: spec.node_id for spec in push_specs.values()}
            children = {node.id: [] for node in nodes}
            for edge in self.structure.edges:
                if edge.source not in children or edge.target not in children:
                    raise ValueError('invalid push dependency endpoint')
                children[edge.source].append(edge.target)
            for sequence in range(len(by_sequence) - 1):
                target = by_sequence[sequence + 1]
                seen, work = set(), [by_sequence[sequence]]
                while work:
                    current_id = work.pop()
                    if current_id not in seen:
                        seen.add(current_id)
                        work.extend(children[current_id])
                if target not in seen:
                    raise ValueError('push call sequence is not ordered by DAG')
        # Memset requires a current storage/geometry provider. Other memory
        # nodes and unqualified empty/wait behavior remain unsupported.
        if any(n.kind not in (0, 1, 3, 4) for n in nodes):
            raise ValueError('unsupported node type requires current provider')
        if len(self.structure.common_attributes) not in (0, 52):
            raise ValueError('invalid common attribute section')
        if self.structure.common_attributes and struct.unpack_from('<I', self.structure.common_attributes)[0] & ~0x1ff:
            raise ValueError('unknown common kernel attribute')
        strings, symbol_offsets = bytearray(), {}
        node_bytes, param_index, param_data, arg_data = bytearray(), bytearray(), bytearray(), bytearray()
        event_flags, event_owners, memset_owners, memset_sources = {}, [], [], []
        function_owners, push_sources = [], []
        current_functions = []
        attention_sources = []
        captured_sources = []
        binary_identities = {}
        for node in nodes:
            entry = bytearray(168)
            struct.pack_into('<IB', entry, 0, node.id, node.kind)
            if node.kind == 0:
                binding = kernels[node.id]
                current = self.registry.resolve(binding.requirement)
                if current.scope != self.scope:
                    raise ValueError('stale or foreign current kernel')
                _owner(current.owner, 'function', self.scope)
                function_owners.append(current.owner)
                binary = binding.current_binary
                cached = binary_identities.get(id(binary))
                if cached is None:
                    cached = (binary, identify_current_binary(binary))
                    binary_identities[id(binary)] = cached
                retained, identity = cached
                if retained is not binary or identity.sha256 != current.variant.binary_sha256:
                    raise ValueError('current function binary identity mismatch')
                if identity.foundry_crc64 == 0 or current.variant.symbol != binding.requirement.variants[self.scope.rank].symbol:
                    raise ValueError('current function identity mismatch')
                if node.launch != binding.current_launch or node.function_attributes != binding.current_function_attributes:
                    raise ValueError('current function geometry/attributes mismatch')
                if (len(node.launch) != 7 or any(type(v) is not int or not 0 < v < _UINT32 for v in node.launch[:6])
                        or type(node.launch[6]) is not int or not 0 <= node.launch[6] < _UINT32
                        or len(node.function_attributes) != 6
                        or any(type(v) is not int or not -(2**31) <= v < 2**31 for v in node.function_attributes)
                        or len(node.node_attributes) != 52 or len(node.extension_attributes) != 3):
                    raise ValueError('invalid kernel structural attributes')
                if (struct.unpack_from('<I', node.node_attributes)[0] & ~0x1ff
                        or node.extension_attributes[0] & ~3
                        or not node.extension_attributes[0] & 1 and node.extension_attributes[1]
                        or not node.extension_attributes[0] & 2 and node.extension_attributes[2]):
                    raise ValueError('unknown kernel node attribute/extension')
                symbol = current.variant.symbol
                current_functions.append((node.id, identity.foundry_crc64,
                                          symbol, identity.sha256, current.function,
                                          current.owner, binding.requirement))
                if symbol == PUSH_SYMBOL and not isinstance(binding, CurrentPushNode):
                    raise ValueError('push symbol requires current PushGroupReady node')
                if symbol == PULL_SYMBOL:
                    if (not isinstance(binding, CurrentRegisteredPullNode)
                            or binding.template_identity != self.structural_sha256
                            or len(binding.current_arguments) != 1
                            or len(binding.current_arguments[0]) != 104
                            or binding.current_extra or binding.parameter_spans):
                        raise ValueError('pull symbol requires current group registration provider')
                    binding.registration_owner.require_registered_pull(
                        self.scope, self.structural_sha256, node.id,
                        binding.current_arguments[0])
                if symbol not in symbol_offsets:
                    encoded = symbol.encode()
                    if not encoded or b'\0' in encoded:
                        raise ValueError('invalid current function symbol')
                    symbol_offsets[symbol] = (len(strings), len(encoded))
                    strings += encoded + b'\0'
                name_offset, name_length = symbol_offsets[symbol]
                struct.pack_into('<7I', entry, 8, *node.launch)
                struct.pack_into('<QII', entry, 36, identity.foundry_crc64, name_offset, name_length)
                struct.pack_into('<6i', entry, 52, *node.function_attributes)
                entry[76:128] = node.node_attributes
                entry[144:147] = bytes(node.extension_attributes)
                if isinstance(binding, CurrentPushNode):
                    self.scope.require_same(binding.scope)
                    if (not isinstance(binding.gate, (PushGroupReady, DistributedPushReady)) or symbol != PUSH_SYMBOL
                            or current.variant.abi_sha256 != collective_abi_identity('push')
                            or binding.gate.template_identity != self.structural_sha256):
                        raise ValueError('push gate/template/symbol/typed ABI mismatch')
                    # The public gate accessor rechecks all four rank owners.
                    self.scope.require_same(binding.gate.current_scope(self.scope.rank))
                    packed = binding.gate.current_packed(self.scope.rank, binding.sequence, binding.call_id)
                    if type(packed) is not bytes or len(packed) != 80:
                        raise ValueError('current push pack must be immutable 80B')
                    blobs = (packed,)
                    push_sources.append((binding.gate, self.scope.rank,
                                         binding.sequence, binding.call_id, packed))
                    packing, parameter_spans = 'params', ()
                elif isinstance(binding, CurrentAttentionNode):
                    packet = binding.packet
                    if (not isinstance(packet, (CurrentGraph63AttentionPacket,
                                                CurrentGraph62AttentionPacket))
                            or packet.node_id != node.id
                            or packet.held.lease.scope != self.scope
                            or not isinstance(packet.packer, (Graph63PacketLibrary,
                                                              Graph62PacketLibrary))
                            or current.variant.abi_sha256 != GRAPH63_ATTENTION_ABI_SHA256
                            or type(packet.blob) is not bytes
                            or len(packet.blob) != PACKET_BYTES):
                        raise ValueError('current FlashInfer node/ABI/source mismatch')
                    packet.require_live()
                    blobs = (packet.blob,)
                    attention_sources.append((packet, packet.blob))
                    packing, parameter_spans = 'params', ()
                elif isinstance(binding, CurrentCapturedKernelNode):
                    _owner(binding.capture_owner, 'operator capture', self.scope)
                    params = binding.current_arguments
                    extra = binding.current_extra
                    spans = binding.parameter_spans
                    if (not isinstance(params, tuple) or type(extra) is not bytes
                            or not isinstance(spans, tuple)
                            or any(type(p) is not bytes or not p for p in params)):
                        raise ValueError('invalid current operator capture arguments')
                    if params and (extra or spans):
                        raise ValueError('mixed current operator capture parameter modes')
                    if params:
                        packing, parameter_spans, blobs = 'params', (), params
                        layout = tuple(map(len, params))
                    else:
                        packing, parameter_spans, blobs = 'extra', spans, (extra,)
                        layout = spans
                    if (current.variant.abi_sha256
                            != current_capture_abi_identity(packing, layout)):
                        raise ValueError('current function/capture ABI mismatch')
                    captured_sources.append((binding, blobs))
                else:
                    if binding.packing not in ('params', 'extra') or not binding.arguments:
                        raise ValueError('missing or unsupported current argument ABI')
                    if (not isinstance(binding.arguments, tuple)
                            or any(not isinstance(a, Argument) for a in binding.arguments)
                            or current.variant.abi_sha256 != digest([asdict(a) for a in binding.arguments])):
                        raise ValueError('current function/typed argument ABI mismatch')
                    scalar_values = dict(binding.scalars)
                    if len(scalar_values) != len(binding.scalars):
                        raise ValueError('duplicate current scalar binding')
                    expected_scalars = {f.source for arg in binding.arguments for f in arg.fields if f.kind == 'scalar'}
                    if set(scalar_values) != expected_scalars:
                        raise ValueError('missing or unconsumed current scalar')
                    blobs = tuple(_pack_argument(arg, scalar_values, self.catalog, self.scope)
                                  for arg in binding.arguments)
                    packing, parameter_spans = binding.packing, binding.parameter_spans
                index_offset = len(param_index)
                if packing == 'params':
                    if parameter_spans:
                        raise ValueError('unexpected extra argument spans')
                    for blob in blobs:
                        param_index += struct.pack('<II', len(param_data), len(blob))
                        param_data += blob
                    extra_offset, extra_size = 0xffffffff, 0
                    num_params = len(blobs)
                else:
                    if len(blobs) != 1 or not parameter_spans:
                        raise ValueError('extra mode requires one fully declared buffer and spans')
                    cursor = 0
                    for start, size in parameter_spans:
                        if (type(start) is not int or type(size) is not int
                                or start < cursor or size <= 0
                                or start + size > len(blobs[0])
                                or (start != cursor and not isinstance(binding, CurrentCapturedKernelNode))
                                or any(blobs[0][cursor:start])):
                            raise ValueError('invalid extra parameter span')
                        param_index += struct.pack('<II', start, size)
                        cursor = start + size
                    if (any(blobs[0][cursor:])
                            or cursor != len(blobs[0]) and not isinstance(binding, CurrentCapturedKernelNode)):
                        raise ValueError('extra parameter spans leave unconsumed bytes')
                    extra_offset, extra_size = len(arg_data), len(blobs[0])
                    arg_data += blobs[0]
                    num_params = len(parameter_spans)
                for value in (index_offset, num_params, extra_offset, extra_size):
                    _integer(value, 'kernel parameter offset/count', _UINT32)
                struct.pack_into('<4I', entry, 128, index_offset, num_params, extra_offset, extra_size)
            elif node.kind == 1:
                memset = memsets[node.id]
                self.scope.require_same(memset.scope)
                _owner(memset.owner, 'memset', self.scope)
                if (not isinstance(memset.resource, str) or not memset.resource
                        or type(memset.offset) is not int or memset.offset < 0
                        or type(memset.element_size) is not int
                        or memset.element_size not in (1, 2, 4)
                        or type(memset.width) is not int or memset.width <= 0
                        or type(memset.height) is not int or memset.height <= 0
                        or type(memset.pitch) is not int
                        or (memset.pitch == 0 and memset.height != 1)
                        or (memset.pitch != 0 and
                            (memset.pitch < memset.width * memset.element_size
                             or memset.pitch % memset.element_size))
                        or type(memset.value) is not int
                        or not 0 <= memset.value < 2 ** (8 * memset.element_size)):
                    raise ValueError('invalid current memset geometry')
                storage = self.catalog.resource(memset.resource)
                end = (memset.offset + (memset.height - 1) * memset.pitch
                       + memset.width * memset.element_size)
                if (not storage.initialized or end > storage.nbytes
                        or storage.dtype not in ('uint8', 'opaque', 'int32', 'float32', 'bfloat16')
                        or memset.offset % memset.element_size
                        or (storage.address + memset.offset) % memset.element_size):
                    raise ValueError('current memset destination is not live storage')
                dst = storage.address + memset.offset
                struct.pack_into('<QI4xQQI4xQ', entry, 8, dst,
                                 memset.element_size, memset.height,
                                 memset.pitch, memset.value, memset.width)
                memset_owners.append(memset.owner)
                memset_sources.append((memset, (memset.resource, memset.offset,
                                               memset.element_size, memset.width,
                                               memset.height, memset.pitch,
                                               memset.value), memset.owner))
            else:
                event = events[node.id]
                self.scope.require_same(event.scope)
                _owner(event.owner, 'event', self.scope)
                if type(event.event_id) is not int or not -(2**31) <= event.event_id < 2**31 or event.flags not in (0, 2):
                    raise ValueError('invalid current event ID/flags')
                if event.event_id in event_flags and event_flags[event.event_id] != (event.flags, id(event.owner)):
                    raise ValueError('inconsistent current event flags/owner')
                event_flags[event.event_id] = (event.flags, id(event.owner))
                event_owners.append(event.owner)
                struct.pack_into('<iI', entry, 8, event.event_id, event.flags)
            node_bytes += entry
        edge_bytes = _edges(self.structure)
        generator_bytes, generator_owners = _generators(self.generators, self.scope)
        allocator_bytes = _allocator(self.allocator, self.scope)
        output_bytes = _output(self.output, self.required_output_view, self.catalog, self.scope)
        sections = (bytes(strings), bytes(node_bytes), edge_bytes, bytes(param_index),
                    bytes(param_data), bytes(arg_data), self.structure.common_attributes,
                    generator_bytes, allocator_bytes, output_bytes, self.topology_key.encode())
        if any(len(part) >= _UINT32 for part in sections):
            raise ValueError('v2 section exceeds 32-bit node references')
        flags = 0x20 | (1 if sections[6] else 0) | (2 if edge_bytes else 0) | 4 | 8 | (16 if generator_bytes else 0)
        header = _HEADER.pack(b'CUGRAPH\0', 2, flags, len(nodes), len(self.structure.edges),
                              len(self.generators), 11, len(symbol_offsets), 0, bytes(24))
        self.catalog.require_live(self.scope)
        self.registry.require_live(self.scope)
        result = ValidatedCurrentV2Sections(self.scope, self.structural_sha256,
            sections, header, self.catalog, self.registry, self.output.owner,
            self.allocator.owner, generator_owners, tuple(event_owners), tuple(function_owners),
            tuple(push_sources), tuple(attention_sources),
            tuple(captured_sources), tuple(current_functions), tuple(memset_owners),
            tuple(memset_sources))
        result.require_live()
        return result


def _index(values, expected_type, name):
    if not isinstance(values, tuple):
        raise ValueError(f'invalid current {name} collection')
    result = {}
    for value in values:
        if not isinstance(value, expected_type) or type(value.node_id) is not int or value.node_id in result:
            raise ValueError(f'duplicate or invalid current {name} node')
        result[value.node_id] = value
    return result


def _pack_argument(argument, scalars, catalog, scope):
    if not isinstance(argument, Argument):
        raise ValueError('typed current ABI argument required')
    argument.validate()
    blob = bytearray(argument.size)
    for field in argument.fields:
        if field.kind == 'resource':
            if field.owner != 'self':
                raise ValueError('peer resource requires separate current provider')
            info = catalog.resource(field.source)
            scope.require_same(info.scope)
            if not info.initialized or field.resource_offset + field.extent > info.nbytes:
                raise ValueError('current resource range/initialization mismatch')
            value = info.address + field.resource_offset
        elif field.kind == 'scalar':
            value = scalars[field.source]
        else:
            value = 0 if field.kind == 'padding' else field.source
        if type(value) is not int:
            raise ValueError('non-integer current ABI field')
        try:
            blob[field.offset:field.offset + field.size] = value.to_bytes(field.size, 'little', signed=field.signed)
        except OverflowError as error:
            raise ValueError('current ABI field does not fit') from error
    return bytes(blob)


def _edges(structure):
    ids = {node.id for node in structure.nodes}
    seen, data = set(), bytearray()
    incoming = {node: 0 for node in ids}
    children = {node: [] for node in ids}
    for edge in structure.edges:
        value = (edge.source, edge.target, edge.from_port, edge.to_port, edge.edge_type)
        if (edge.source not in ids or edge.target not in ids or edge.source == edge.target or value in seen
                or (edge.from_port, edge.to_port, edge.edge_type) not in ((0, 0, 0), (1, 0, 1))):
            raise ValueError('invalid representative dependency')
        seen.add(value)
        data += _EDGE.pack(*value, 0)
        incoming[edge.target] += 1
        children[edge.source].append(edge.target)
    if len(ids) > 1 and not data:
        raise ValueError('missing complete representative DAG')
    ready = deque(node for node, degree in incoming.items() if degree == 0)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        for child in children[node]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    if visited != len(ids):
        raise ValueError('cyclic representative DAG')
    return bytes(data)


def _generators(generators, scope):
    if not isinstance(generators, tuple):
        raise ValueError('explicit current generator collection required')
    seen, data, owners = set(), bytearray(), []
    for gen in generators:
        if not isinstance(gen, CurrentGenerator):
            raise ValueError('invalid current generator')
        scope.require_same(gen.scope)
        _owner(gen.owner, 'generator', scope)
        for name, value in (('generator ID', gen.state_id), ('seed', gen.seed), ('increment', gen.wholegraph_increment)):
            _integer(value, name)
        if gen.state_id in seen:
            raise ValueError('duplicate current generator ID')
        seen.add(gen.state_id)
        owners.append(gen.owner)
        data += struct.pack('<QQQ', gen.state_id, gen.seed, gen.wholegraph_increment)
    return bytes(data), tuple(owners)


def _allocator(alloc, scope):
    if not isinstance(alloc, CurrentAllocator):
        raise ValueError('current allocator/VMM provider required')
    scope.require_same(alloc.scope)
    _owner(alloc.owner, 'allocator', scope)
    for name, value in (('region base', alloc.region_base), ('region size', alloc.region_nbytes),
                        ('cursor', alloc.cursor), ('start base', alloc.start_base_addr)):
        _integer(value, name)
    if (not alloc.region_base or not alloc.region_nbytes or alloc.region_base + alloc.region_nbytes > _UINT64
            or not alloc.region_base <= alloc.cursor == alloc.start_base_addr < alloc.region_base + alloc.region_nbytes
            or alloc.events != ()):
        raise ValueError('unsupported current allocator event/cursor layout')
    return json.dumps({'start_base_addr': alloc.start_base_addr, 'events': []}, separators=(',', ':')).encode()


def _output(output, required_view, catalog, scope):
    if not isinstance(output, CurrentOutput):
        raise ValueError('current output provider required')
    scope.require_same(output.scope)
    _owner(output.owner, 'output', scope)
    if not isinstance(output.view, TensorView):
        raise ValueError('typed output view required')
    if not isinstance(required_view, TensorView):
        raise ValueError('independent required output view required')
    required_view.validate()
    output.view.validate()
    if output.view != required_view or catalog.resolve(required_view) != catalog.resolve(output.view):
        raise ValueError('current output differs from required output view')
    if (output.view.dtype != 'float32' or type(output.dtype_enum) is not int or output.dtype_enum != 6
            or type(output.device_type) is not int or output.device_type != 1
            or type(output.requires_grad) is not bool or output.requires_grad
            or type(output.numel) is not int or output.numel != math.prod(output.view.shape)
            or type(output.element_size) is not int or output.element_size != 4):
        raise ValueError('unsupported or inconsistent current output ABI')
    ptr = catalog.resolve(output.view)
    data = {'type': 1, 'tensors': [dict(data_ptr=ptr, sizes=list(output.view.shape),
            strides=list(output.view.stride), dtype=output.dtype_enum,
            device_type=output.device_type, device_index=scope.device,
            requires_grad=False, numel=output.numel, element_size=output.element_size)]}
    return json.dumps(data, separators=(',', ':')).encode()
