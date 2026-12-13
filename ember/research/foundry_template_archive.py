"""Captured-binding bridge for Foundry v2 archives, with exact binary lowering.

Shared nodes/attributes/DAG stay immutable. Rank kernel identities, parameter
sections and output metadata remain capture-backed. No claim of semantic ABI
recovery or eliminated capture. Both baseline and template use the same codec.
"""
from __future__ import annotations
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import struct
import zlib

from .captured_template import bind, encode, factor


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Codec:
    def __init__(self, name):
        self.name = name
        if name == 'zstd':
            self.lib = ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
            for name, arguments in (
                ('ZSTD_compressBound', [ctypes.c_size_t]),
                ('ZSTD_compress', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]),
                ('ZSTD_decompress', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]),
                ('ZSTD_isError', [ctypes.c_size_t])):
                function = getattr(self.lib, name)
                function.argtypes, function.restype = arguments, ctypes.c_size_t
        elif name != 'zlib':
            raise ValueError('unsupported codec')

    def compress(self, data):
        if self.name == 'zlib':
            return zlib.compress(data, 3)
        target = ctypes.create_string_buffer(self.lib.ZSTD_compressBound(len(data)))
        size = self.lib.ZSTD_compress(target, len(target), data, len(data), 3)
        if self.lib.ZSTD_isError(size):
            raise ValueError('zstd compression failed')
        return target.raw[:size]

    def decompress(self, data, size):
        if self.name == 'zlib':
            result = zlib.decompress(data)
        else:
            target = ctypes.create_string_buffer(size)
            actual = self.lib.ZSTD_decompress(target, size, data, len(data))
            if self.lib.ZSTD_isError(actual) or actual != size:
                raise ValueError('zstd decompression failed or size mismatch')
            result = target.raw[:actual]
        if len(result) != size:
            raise ValueError('blob size mismatch')
        return result


class BlobStore:
    def __init__(self, root, codec):
        self.root, self.codec = root, Codec(codec)
        self.cache = {}

    def put(self, data):
        key = sha(data)
        path = self.root / key
        if not path.exists():
            path.write_bytes(self.codec.compress(data))
        return dict(sha256=key, size=len(data))

    def get(self, ref):
        key, size = ref['sha256'], ref['size']
        if (len(key) != 64 or any(c not in '0123456789abcdef' for c in key)
                or type(size) is not int or not 0 <= size <= 2**31):
            raise ValueError('invalid blob reference')
        if key not in self.cache:
            raw = self.codec.decompress((self.root / key).read_bytes(), size)
            if sha(raw) != key:
                raise ValueError('blob content mismatch')
            self.cache[key] = raw
        data = self.cache[key]
        if len(data) != size:
            raise ValueError('cached blob size mismatch')
        return data


def binary_slots(data):
    """Only explicit v2 fields: kernel identities, raw params, output metadata.

    Node table includes event nodes and full kernel/cluster attributes. They,
    all dependency bytes and allocator/generator state must remain identical
    across ranks to share this template. Different structures are rejected.
    """
    if len(data) < 328:
        raise ValueError('truncated binary')
    magic, version, flags, nodes, edges, generators, sections, strings, missing_attrs, reserved = struct.unpack_from('<8s8I24s', data)
    if magic != b'CUGRAPH\0' or version != 2 or sections != 11 or reserved != bytes(24):
        raise ValueError('requires the qualified Foundry v2 layout')
    directory, intervals = {}, []
    for index in range(11):
        kind, pad, offset, size = struct.unpack_from('<IIQQ', data, 64 + index * 24)
        if kind != index or pad or offset < 328 or offset + size > len(data):
            raise ValueError('invalid section directory')
        directory[kind] = (offset, size)
        if size:
            intervals.append((offset, offset + size))
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError('overlapping sections')
    if directory[1][1] != nodes * 168 or directory[2][1] != edges * 12:
        raise ValueError('invalid node/dependency counts')
    slots = []
    identities = set()
    for index in range(nodes):
        start = directory[1][0] + index * 168
        identity, kind = struct.unpack_from('<IB', data, start)
        if identity in identities or kind > 5:
            raise ValueError('invalid node identity/type')
        identities.add(identity)
        if kind == 0:
            # BinNodeEntry header 8 bytes; BinKernelNode binary_hash offset 28.
            slots.append(dict(offset=start + 36, size=8, role='kernel_binary_identity', node=identity))
    for kind, role in ((4, 'captured_kernel_parameters'), (5, 'captured_extra_arguments'), (9, 'rank_output_metadata')):
        offset, size = directory[kind]
        if size:
            slots.append(dict(offset=offset, size=size, role=role))
    return sorted(slots, key=lambda s: s['offset'])


def split_binary(data):
    slots = binary_slots(data)
    common = bytearray(data)
    payload = bytearray()
    for slot in slots:
        start, size = slot['offset'], slot['size']
        payload.extend(common[start:start + size])
        common[start:start + size] = bytes(size)
    return bytes(common), slots, bytes(payload)


def join_binary(common, slots, payload):
    expected = binary_slots(common)
    if slots != expected or len(payload) != sum(s['size'] for s in slots):
        raise ValueError('binary binding layout mismatch')
    result = bytearray(common)
    cursor = 0
    for slot in slots:
        start, size = slot['offset'], slot['size']
        if any(result[start:start + size]):
            raise ValueError('template slot is not empty')
        result[start:start + size] = payload[cursor:cursor + size]
        cursor += size
    return bytes(result)


def pack(source: Path, output: Path, mode='template', codec='zstd'):
    if mode not in ('template', 'baseline') or output.exists():
        raise ValueError('invalid mode or output already exists')
    source = source.resolve(strict=True)
    if output.resolve().is_relative_to(source):
        raise ValueError('package must be outside source archive')
    ranks = sorted(p for p in source.glob('rank_*') if p.is_dir())
    if [r.name for r in ranks] != ['rank_0', 'rank_1', 'rank_2', 'rank_3']:
        raise ValueError('bridge currently qualifies TP4 only')
    names = sorted(p.name for p in ranks[0].glob('graph_[0-9]*.json'))
    if not names or any(sorted(p.name for p in r.glob('graph_[0-9]*.json')) != names for r in ranks):
        raise ValueError('rank graph sets differ')
    output.mkdir()
    (output / 'blobs').mkdir()
    store = BlobStore(output / 'blobs', codec)
    manifest = dict(format_version=1, mode=mode, codec=codec, capture_backed=True,
                    semantic_bindings=False, ranks=[p.name for p in ranks], files={}, graphs=[])
    specialized = {str((r / name).relative_to(source)) for r in ranks for name in names}
    specialized |= {str(Path(p).with_suffix('.cugraph')) for p in specialized}
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('source archive may not contain symlinks')
        if path.is_file() and str(path.relative_to(source)) not in specialized:
            manifest['files'][path.relative_to(source).as_posix()] = store.put(path.read_bytes())
    for name in names:
        records = [json.loads((rank / name).read_bytes()) for rank in ranks]
        binaries = [(rank / name).with_suffix('.cugraph').read_bytes() for rank in ranks]
        if mode == 'baseline':
            for rank, record, binary in zip(ranks, records, binaries):
                manifest['files'][f'{rank.name}/{name}'] = store.put(encode(record))
                manifest['files'][f'{rank.name}/{Path(name).with_suffix(".cugraph")}'] = store.put(binary)
            continue
        common, slots, _ = split_binary(binaries[0])
        bindings = []
        for binary in binaries:
            other, other_slots, payload = split_binary(binary)
            if other != common or other_slots != slots:
                raise ValueError(f'non-bindable rank structure/attribute difference: {name}')
            if join_binary(common, slots, payload) != binary:
                raise ValueError('binary round trip failed')
            bindings.append(dict(payload=store.put(payload), sha256=sha(binary)))
        json_template, json_bindings = factor(records)
        for original, values in zip(records, json_bindings):
            if encode(bind(json_template, values)) != encode(original):
                raise ValueError('JSON round trip failed')
        manifest['graphs'].append(dict(name=name, common=store.put(common), slot_schema_sha256=sha(encode(slots)),
            bindings=bindings, json_template=store.put(encode(json_template)),
            json_bindings=[store.put(encode(v)) for v in json_bindings],
            json_sha256=[sha(encode(r)) for r in records]))
    (output / 'manifest.json').write_bytes(encode(manifest))
    return dict(mode=mode, graphs_per_rank=len(names), package_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
                source_archive_bytes=sum(p.stat().st_size for p in source.rglob('*') if p.is_file()),
                captured_bindings=True, semantic_bindings=False)


def materialize(package: Path, output: Path):
    if output.exists():
        raise ValueError('destination must be new')
    manifest = json.loads((package / 'manifest.json').read_bytes())
    if manifest.get('format_version') != 1 or manifest.get('mode') not in ('template', 'baseline'):
        raise ValueError('unsupported package')
    if manifest['ranks'] != ['rank_0', 'rank_1', 'rank_2', 'rank_3']:
        raise ValueError('unsupported ranks')
    store = BlobStore(package / 'blobs', manifest['codec'])
    output.mkdir()
    def write(name, data):
        path = output / name
        if not path.resolve().is_relative_to(output.resolve()) or path.exists():
            raise ValueError('invalid or duplicate output path')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name, ref in manifest['files'].items():
        write(name, store.get(ref))
    for graph in manifest['graphs']:
        if len(graph['bindings']) != 4 or len(graph['json_bindings']) != 4 or len(graph['json_sha256']) != 4:
            raise ValueError('incomplete rank bindings')
        common = store.get(graph['common'])
        slots = binary_slots(common)
        if sha(encode(slots)) != graph['slot_schema_sha256']:
            raise ValueError('binary slot schema mismatch')
        json_template = json.loads(store.get(graph['json_template']))
        for rank, binary_binding, json_binding, expected_json in zip(manifest['ranks'], graph['bindings'], graph['json_bindings'], graph['json_sha256']):
            binary = join_binary(common, slots, store.get(binary_binding['payload']))
            if sha(binary) != binary_binding['sha256']:
                raise ValueError('bound binary identity mismatch')
            record = encode(bind(json_template, json.loads(store.get(json_binding))))
            if sha(record) != expected_json:
                raise ValueError('bound JSON identity mismatch')
            write(f'{rank}/{graph["name"]}', record)
            write(f'{rank}/{Path(graph["name"]).with_suffix(".cugraph")}', binary)
    return dict(files=sum(p.is_file() for p in output.rglob('*')), mode=manifest['mode'],
                bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
