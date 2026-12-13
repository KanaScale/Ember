"""Address-free node/argument layout compiled before online restoration.

The tape fixes byte destinations, not the semantics of opaque arguments.
Every argument value still needs an explicit current Framework provider.
"""
from functools import lru_cache
import hashlib
import json
import importlib.util
from pathlib import Path
import struct

from .current_v2_sections import _HEADER, _allocator, _output, _owner
from ember.bindings.foundry_binary_identity import identify_current_binary

MAGIC = b'EMABI001'
HEADER = struct.Struct('<8s4I32s')


def compile_program(structure, layouts):
    entries, indexes = bytearray(), bytearray()
    parameter_bytes = extra_bytes = 0
    expected = {n.id for n in structure.nodes if n.kind == 0}
    if set(layouts) != expected:
        raise ValueError('incomplete offline ABI coverage')
    for node in structure.nodes:
        entry = bytearray(168)
        struct.pack_into('<IB', entry, 0, node.id, node.kind)
        if node.kind == 0:
            spans, extent = layouts[node.id]
            if not spans or type(extent) is not int or extent < 0:
                raise ValueError('invalid offline ABI layout')
            start = len(indexes)
            cursor = 0
            for offset, size in spans:
                if (type(offset) is not int or type(size) is not int or
                        offset < cursor or size <= 0 or size > 2**24):
                    raise ValueError('invalid offline ABI span')
                cursor = offset + size
                if extent:
                    if cursor > extent: raise ValueError('offline extra ABI extent')
                    indexes += struct.pack('<II', offset, size)
                else:
                    indexes += struct.pack('<II', parameter_bytes, size)
                    parameter_bytes += size
            struct.pack_into('<7I', entry, 8, *node.launch)
            struct.pack_into('<6i', entry, 52, *node.function_attributes)
            entry[76:128] = node.node_attributes
            entry[144:147] = bytes(node.extension_attributes)
            struct.pack_into('<4I', entry, 128, start, len(spans),
                             extra_bytes if extent else 0xffffffff, extent)
            extra_bytes += extent
        elif node.kind not in (1, 3, 4):
            raise ValueError('unsupported offline node kind')
        entries += entry
    return HEADER.pack(MAGIC, len(structure.nodes), len(indexes), parameter_bytes,
                       extra_bytes, bytes.fromhex(structure.structural_sha256)) + entries + indexes


def layouts_from_representative(raw, structure):
    """Read only ABI spans. Never return representative argument bytes."""
    directory = [struct.unpack_from('<IIQQ', raw, 64+24*i) for i in range(11)]
    table = raw[directory[1][2]:directory[1][2]+directory[1][3]]
    indexes = raw[directory[3][2]:directory[3][2]+directory[3][3]]
    result = {}
    for index, node in enumerate(structure.nodes):
        if node.kind != 0: continue
        entry = table[index*168:(index+1)*168]
        node_id, = struct.unpack_from('<I', entry)
        start, count, extra_offset, extra_size = struct.unpack_from('<4I', entry, 128)
        if node_id != node.id or start+count*8 > len(indexes):
            raise ValueError('representative ABI index mismatch')
        spans = [struct.unpack_from('<II', indexes, start+8*i) for i in range(count)]
        if not extra_size:
            # Capture parameter offsets index the archive data, not a host ABI.
            # Explicit offsets here describe independent complete arguments.
            offset=0; contiguous=[]
            for _, size in spans:
                contiguous.append((offset,size)); offset+=size
            spans=contiguous
        result[node.id]=(tuple(spans),extra_size)
    return result


@lru_cache(maxsize=128)
def load_program(directory, topology, structural_sha):
    root=Path(directory)
    manifest=json.loads((root/'manifest.json').read_bytes())
    if manifest.get('kind') != 'ember-offline-abi-layout-v1':
        raise ValueError('invalid offline ABI manifest')
    row=manifest['graphs'][topology]
    if row['structural_sha256'] != structural_sha:
        raise ValueError('offline ABI structure mismatch')
    if Path(row['file']).name != row['file']:
        raise ValueError('offline ABI filename must be local')
    data=(root/row['file']).read_bytes()
    if hashlib.sha256(data).hexdigest()!=row['sha256']:
        raise ValueError('offline ABI program identity mismatch')
    magic, count, indexes, params, extra, identity=HEADER.unpack_from(data)
    if (magic!=MAGIC or identity.hex()!=structural_sha or
            len(data)!=HEADER.size+count*168+indexes):
        raise ValueError('invalid offline ABI program')
    return data


def produce_compiled(*, directory, structure, scope, kernels, owners, event_map,
                     memset_map, catalog, output, allocator, topology_key,
                     retained_gates, skip_repeated_checks):
    native = load_native(directory)
    from .batch_current_binding import BatchCurrentSections
    from .current_v2_sections import _edges
    plan=load_program(directory,topology_key,structure.structural_sha256)
    identities={}
    for record, _ in kernels.values():
        binary=record['binary_bytes']
        if type(binary) is not bytes: raise ValueError('current binary bytes required')
        if id(binary) not in identities:
            identities[id(binary)]=identify_current_binary(binary)
        identity=identities[id(binary)]
        if identity.sha256!=record['binary_sha256'] or identity.foundry_crc64!=record['binary_hash']:
            raise ValueError('current batch binary identity mismatch')
    patches={}
    for node in structure.nodes:
        if node.kind == 0: continue
        if node.kind == 1:
            value=memset_map[node.id]
            _owner(value.owner,'memset',scope);scope.require_same(value.scope)
            storage=catalog.resource(value.resource)
            end=value.offset+(value.height-1)*value.pitch+value.width*value.element_size
            if (any(type(v) is not int for v in (value.offset,value.element_size,value.width,value.height,value.pitch,value.value))
                    or value.element_size not in (1,2,4) or value.width<=0 or value.height<=0
                    or value.offset<0 or end>storage.nbytes or not storage.initialized
                    or value.offset%value.element_size or (storage.address+value.offset)%value.element_size
                    or storage.dtype not in ('uint8','opaque','int32','float32','bfloat16')
                    or (value.pitch==0 and value.height!=1)
                    or (value.pitch and (value.pitch<value.width*value.element_size or value.pitch%value.element_size))
                    or not 0<=value.value<2**(8*value.element_size)):
                raise ValueError('invalid current memset range/geometry')
            patches[node.id]=struct.pack('<QI4xQQI4xQ',storage.address+value.offset,
                value.element_size,value.height,value.pitch,value.value,value.width)
            owners.append(value.owner)
        else:
            event=event_map[node.id]
            scope.require_same(event.scope);_owner(event.owner,'event',scope)
            if event.flags not in (0,2):raise ValueError('invalid current event flags')
            patches[node.id]=struct.pack('<iI',event.event_id,event.flags)
            owners.append(event.owner)
    strings, entries, indexes, params, extras, records, name_count=native.bind(plan,kernels,patches)
    edge_bytes=_edges(structure)
    sections=(strings,entries,edge_bytes,indexes,params,extras,structure.common_attributes,b'',
              _allocator(allocator,scope),_output(output,output.view,catalog,scope),topology_key.encode())
    flags=0x20|(1 if sections[6] else 0)|(2 if edge_bytes else 0)|4|8
    header=_HEADER.pack(b'CUGRAPH\0',2,flags,len(structure.nodes),len(structure.edges),0,11,name_count,0,bytes(24))
    owners.extend((allocator.owner,catalog))
    result=BatchCurrentSections(scope,structure,sections,header,records,owners,output.owner,skip_repeated_checks)
    result.retained_gates=retained_gates
    return result


@lru_cache(maxsize=1)
def load_native(directory):
    root=Path(directory).resolve()
    manifest=json.loads((root/'manifest.json').read_bytes())
    name=manifest['native_file']
    if Path(name).name!=name:raise ValueError('invalid native ABI filename')
    path=root/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['native_sha256']:
        raise ValueError('native ABI binder identity mismatch')
    spec=importlib.util.spec_from_file_location('ember_abi_program_native',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
