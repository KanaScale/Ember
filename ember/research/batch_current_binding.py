"""Consume owned current-call batches once, producing the existing native ABI.

No per-node semantic registry round trip. Current argument bytes are copied
into an immutable payload; source captures and communication owners stay live.
"""
from dataclasses import dataclass
from collections import deque
import struct

from ember.bindings.collective_binding import PUSH_SYMBOL, PULL_SYMBOL
from .current_v2_sections import (_HEADER, _DIRECTORY, _edges, _allocator, _output,
                                  _owner, CurrentAllocator)
from ember.bindings.foundry_binary_identity import identify_current_binary


@dataclass(frozen=True)
class CurrentCaptureBatch:
    capture: object
    source: str
    graph_index: int

    def __len__(self):
        return len(self.capture.records)




def check_push_order(structure, ordered_ids):
    if not ordered_ids:
        return
    sequence = {node_id: i for i, node_id in enumerate(ordered_ids)}
    if len(sequence) != len(ordered_ids):
        raise ValueError('duplicate push sequence')
    children = {n.id: [] for n in structure.nodes}
    incoming = {n.id: 0 for n in structure.nodes}
    if not sequence.keys() <= children.keys():
        raise ValueError('missing push node')
    for edge in structure.edges:
        if edge.source not in children or edge.target not in children:
            raise ValueError('invalid push dependency endpoint')
        children[edge.source].append(edge.target)
        incoming[edge.target] += 1
    ready = deque(n for n, degree in incoming.items() if not degree)
    order = []
    while ready:
        node = ready.popleft(); order.append(node)
        for child in children[node]:
            incoming[child] -= 1
            if not incoming[child]: ready.append(child)
    if len(order) != len(children):
        raise ValueError('cyclic push graph')
    absent = len(ordered_ids)
    following = {}
    for node in reversed(order):
        following[node] = min((sequence.get(child, following[child])
                               for child in children[node]), default=absent)
    if any(following[node] != index+1 for index, node in enumerate(ordered_ids)):
        raise ValueError('push call sequence is not ordered by DAG')


class BatchCurrentSections:
    def __init__(self, scope, structure, sections, header, records, owners,
                 output_owner, skip_repeated_checks):
        self.scope = scope
        self.structural_sha256 = structure.structural_sha256
        self.sections, self.header = tuple(sections), header
        self.current_functions = tuple(records)
        self.owners, self.output_owner = tuple(owners), output_owner
        self.skip_repeated_checks = skip_repeated_checks
        offset = 64 + 11 * 24
        directory, body = bytearray(), bytearray()
        for index, part in enumerate(self.sections):
            directory += _DIRECTORY.pack(index, 0, offset, len(part))
            body += part + bytes((-len(part)) % 8)
            offset += (len(part)+7) & ~7
        hashes = {r[0]: r[1] for r in records}
        self._payload = (header + bytes(directory) + bytes(body),
                         tuple(hashes.get(n.id, 0) for n in structure.nodes),
                         self.current_functions)
        self._check_all()

    def _check_all(self):
        _owner(self.output_owner, 'output', self.scope)
        for owner in self.owners:
            _owner(owner, 'batch source', self.scope)

    def require_live(self):
        # Same explicit disposable timing mode as the established producer.
        # Even there the output/VMM lease remains checked on every submission.
        if self.skip_repeated_checks:
            _owner(self.output_owner, 'output', self.scope)
        else:
            self._check_all()

    def native_payload(self):
        self.require_live()
        return self._payload

    def to_binary_for_cpu_test(self):
        self.require_live()
        return self._payload[0]


def produce_batch_current(*, structure, scope, batches, catalog, output,
                          allocator, events, topology_key, push=(), memsets=(),
                          skip_repeated_checks=False, _compiled_disabled=False):
    """Push entries: (node_id, function_owner, gate, sequence, call_id)."""
    scope.validate()
    catalog.require_live(scope)
    if not topology_key or '\0' in topology_key:
        raise ValueError('invalid batch topology key')
    kernels, owners, identities = {}, [], {}
    structural_hash = structure.structural_sha256
    node_map = {n.id: n for n in structure.nodes}
    for batch in batches:
        if not isinstance(batch, CurrentCaptureBatch):
            raise ValueError('current call batch required')
        if (batch.source not in ('operator', 'attention', 'norm', 'tail', 'copy', 'pull', 'attention_setup')
                or type(batch.graph_index) is not int or batch.graph_index not in range(64)):
            raise ValueError('invalid current call batch descriptor')
        capture = batch.capture
        _owner(capture, 'current capture', scope)
        owners.append(capture)
        for record in capture.records:
            node_id = record['node_id']
            if node_id in kernels:
                raise ValueError('duplicate current batch node')
            symbol = record['function_name']
            if symbol == PUSH_SYMBOL:
                raise ValueError('push requires current group gate')
            if symbol == PULL_SYMBOL:
                if (batch.source != 'pull' or len(record['arguments']) != 1 or record['extra']
                        or not callable(getattr(capture, 'require_registered_pull', None))):
                    raise ValueError('pull requires current registration')
                capture.require_registered_pull(scope, structural_hash, node_id,
                                                record['arguments'][0]['bytes'])
            kernels[node_id] = (record, capture)
    check_push_order(structure, [row[0] for row in push])
    push_packets = {}
    for gate_id, gate in {id(row[2]): row[2] for row in push}.items():
        rows = [row for row in push if row[2] is gate]
        scope.require_same(gate.current_scope(scope.rank))
        if gate.template_identity != structural_hash:
            raise ValueError('push template identity changed')
        packets = gate.current_batch(scope.rank, tuple((r[3], r[4]) for r in rows))
        push_packets.update((r[0], packet) for r, packet in zip(rows, packets, strict=True))
    for node_id, function, gate, sequence, call_id in push:
        if node_id in kernels or function.symbol != PUSH_SYMBOL:
            raise ValueError('duplicate or invalid current push node')
        _owner(function, 'push function', scope)
        packed = push_packets[node_id]
        if type(packed) is not bytes or len(packed) != 80:
            raise ValueError('invalid current push parameters')
        node = node_map[node_id]
        kernels[node_id] = (dict(node_id=node_id, function_name=function.symbol,
            function_handle=function.function_handle, library_kernel=function.library_kernel,
            binary_bytes=function.binary, binary_hash=function.binary_hash,
            binary_sha256=function.binary_sha256, geometry=node.launch,
            function_attributes=function.function_attributes,
            arguments=[dict(offset=0, size=80, bytes=packed)], extra=b''), function)
        # Retain gates independently of immutable packed parameters.
        if not any(existing is function for existing in owners): owners.append(function)
    # Gate owners are retained even when their per-node packets have been copied.
    retained_gates = tuple({id(row[2]): row[2] for row in push}.values())
    event_map = {v.node_id: v for v in events}
    memset_map = {v.node_id: v for v in memsets}
    if (len(event_map) != len(events) or len(memset_map) != len(memsets)
            or set(kernels) != {n.id for n in structure.nodes if n.kind == 0}
            or set(event_map) != {n.id for n in structure.nodes if n.kind in (3, 4)}
            or set(memset_map) != {n.id for n in structure.nodes if n.kind == 1}
            or any(n.kind not in (0, 1, 3, 4) for n in structure.nodes)):
        raise ValueError('incomplete current batch node coverage')
    import os
    abi_directory = os.environ.get('EMBER_OFFLINE_ABI_PROGRAM')
    if abi_directory and not _compiled_disabled:
        from .offline_abi_program import produce_compiled
        compiled = produce_compiled(directory=abi_directory, structure=structure, scope=scope,
            kernels=kernels, owners=owners, event_map=event_map, memset_map=memset_map,
            catalog=catalog, output=output, allocator=allocator, topology_key=topology_key,
            retained_gates=retained_gates, skip_repeated_checks=skip_repeated_checks)
        if os.environ.get('EMBER_OFFLINE_ABI_VERIFY') == '1':
            reference = produce_batch_current(structure=structure, scope=scope,
                batches=batches, catalog=catalog, output=output, allocator=allocator,
                events=events, topology_key=topology_key, push=push, memsets=memsets,
                skip_repeated_checks=skip_repeated_checks, _compiled_disabled=True)
            if compiled.to_binary_for_cpu_test() != reference.to_binary_for_cpu_test():
                raise ValueError('offline ABI current payload differs from qualified producer')
            print(f'[Ember ABI] rank={scope.rank} graph={topology_key} current-byte-equivalent', flush=True)
        return compiled
    strings, names, entries, indexes, params, extras = bytearray(), {}, bytearray(), bytearray(), bytearray(), bytearray()
    records = []
    for node in structure.nodes:
        entry = bytearray(168)
        struct.pack_into('<IB', entry, 0, node.id, node.kind)
        if node.kind == 0:
            record, owner = kernels[node.id]
            current_launch = getattr(owner, 'current_launch', False) is True
            geometry = tuple(record['geometry']) if current_launch else node.launch
            attributes = tuple(record['function_attributes']) if current_launch else node.function_attributes
            if (len(geometry) != 7 or any(type(v) is not int or not 0 < v < 2**32 for v in geometry[:6])
                    or type(geometry[6]) is not int or not 0 <= geometry[6] < 2**32
                    or len(attributes) != 6 or any(type(v) is not int or not -2**31 <= v < 2**31 for v in attributes)
                    or tuple(record['geometry']) != geometry
                    or tuple(record['function_attributes']) != attributes
                    or type(record['function_handle']) is not int or record['function_handle'] <= 0
                    or type(record['library_kernel']) is not bool):
                raise ValueError('current batch function/launch mismatch')
            binary = record['binary_bytes']
            if type(binary) is not bytes: raise ValueError('current binary bytes required')
            if id(binary) not in identities:
                identities[id(binary)] = (binary, identify_current_binary(binary))
            _, identity = identities[id(binary)]
            if (identity.sha256 != record['binary_sha256'] or identity.foundry_crc64 != record['binary_hash']):
                raise ValueError('current batch binary identity mismatch')
            symbol = record['function_name']
            if not isinstance(symbol, str) or not symbol or '\0' in symbol:
                raise ValueError('invalid current symbol')
            if symbol not in names:
                encoded = symbol.encode(); names[symbol] = (len(strings), len(encoded))
                strings += encoded + b'\0'
            struct.pack_into('<7I', entry, 8, *geometry)
            struct.pack_into('<QII', entry, 36, identity.foundry_crc64, *names[symbol])
            struct.pack_into('<6i', entry, 52, *attributes)
            entry[76:128] = node.node_attributes
            entry[144:147] = bytes(node.extension_attributes)
            arguments, extra = record['arguments'], record['extra']
            if not arguments or type(extra) is not bytes:
                raise ValueError('incomplete current argument layout')
            index_offset = len(indexes)
            if extra:
                cursor = 0
                for arg in arguments:
                    start, size = arg['offset'], arg['size']
                    if (type(start) is not int or type(size) is not int or start < cursor
                            or size <= 0 or start+size > len(extra) or any(extra[cursor:start])
                            or arg.get('bytes') is not None):
                        raise ValueError('invalid current extra spans')
                    indexes += struct.pack('<II', start, size); cursor = start+size
                if any(extra[cursor:]): raise ValueError('invalid current extra padding')
                extra_offset, extra_size = len(extras), len(extra); extras += extra
            else:
                for arg in arguments:
                    blob = arg.get('bytes')
                    if type(blob) is not bytes or not blob or len(blob) != arg['size']:
                        raise ValueError('invalid current parameter bytes')
                    indexes += struct.pack('<II', len(params), len(blob)); params += blob
                extra_offset, extra_size = 0xffffffff, 0
            struct.pack_into('<4I', entry, 128, index_offset, len(arguments), extra_offset, extra_size)
            records.append((node.id, identity.foundry_crc64, symbol, identity.sha256,
                            record['function_handle'], record['library_kernel'], owner))
        elif node.kind == 1:
            value = memset_map[node.id]
            _owner(value.owner, 'memset', scope); scope.require_same(value.scope)
            storage = catalog.resource(value.resource)
            end = value.offset + (value.height-1)*value.pitch + value.width*value.element_size
            if (any(type(v) is not int for v in (value.offset, value.element_size, value.width,
                                                value.height, value.pitch, value.value))
                    or value.element_size not in (1,2,4) or value.width <= 0 or value.height <= 0
                    or value.offset < 0 or end > storage.nbytes or not storage.initialized
                    or value.offset % value.element_size
                    or (storage.address+value.offset) % value.element_size
                    or storage.dtype not in ('uint8','opaque','int32','float32','bfloat16')
                    or (value.pitch == 0 and value.height != 1)
                    or (value.pitch and (value.pitch < value.width*value.element_size or value.pitch % value.element_size))
                    or not 0 <= value.value < 2**(8*value.element_size)):
                raise ValueError('invalid current memset range/geometry')
            struct.pack_into('<QI4xQQI4xQ', entry, 8, storage.address+value.offset,
                value.element_size, value.height, value.pitch, value.value, value.width)
            owners.append(value.owner)
        else:
            event = event_map[node.id]
            scope.require_same(event.scope); _owner(event.owner, 'event', scope)
            if event.flags not in (0,2): raise ValueError('invalid current event flags')
            struct.pack_into('<iI', entry, 8, event.event_id, event.flags); owners.append(event.owner)
        entries += entry
    edge_bytes = _edges(structure)
    sections = (bytes(strings), bytes(entries), edge_bytes, bytes(indexes), bytes(params), bytes(extras),
        structure.common_attributes, b'', _allocator(allocator, scope),
        _output(output, output.view, catalog, scope), topology_key.encode())
    flags = 0x20 | (1 if sections[6] else 0) | (2 if edge_bytes else 0) | 4 | 8
    header = _HEADER.pack(b'CUGRAPH\0', 2, flags, len(structure.nodes), len(structure.edges), 0, 11, len(names), 0, bytes(24))
    owners.extend((allocator.owner, catalog))
    result = BatchCurrentSections(scope, structure, sections, header, records, owners,
                                  output.owner, skip_repeated_checks)
    result.retained_gates = retained_gates
    return result
