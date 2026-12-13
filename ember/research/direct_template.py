"""Section views for direct, capture-backed Foundry cross-rank templates.

No complete rank graph is emitted or reconstructed. Shared section mappings and
rank parameter mappings are consumed by the C++ loader. This does not eliminate
the captures from which opaque rank arguments were obtained.
"""
import json
from pathlib import Path
import struct
import zlib

from .foundry_template_archive import binary_slots, sha

MAGIC = b'EMBSEC01'
COUNT = 13
PREFIX = 16 + COUNT * 24
RANK_SECTIONS = (4, 5, 9)


def container(parts):
    offset, directory, body = PREFIX, bytearray(), bytearray()
    for kind in range(COUNT):
        value = parts.get(kind, b'')
        directory.extend(struct.pack('<IIQQ', kind, 0, offset, len(value)))
        body.extend(value)
        padding = (-len(value)) % 8
        body.extend(bytes(padding))
        offset += len(value) + padding
    return struct.pack('<8sII', MAGIC, COUNT, 0) + directory + body


def sections(raw):
    if len(raw) < PREFIX or struct.unpack_from('<8sII', raw) != (MAGIC, COUNT, 0):
        raise ValueError('invalid direct template container')
    result, ranges = {}, []
    for kind in range(COUNT):
        actual, pad, offset, size = struct.unpack_from('<IIQQ', raw, 16 + kind * 24)
        if actual != kind or pad or offset < PREFIX or offset % 8 or offset + size > len(raw):
            raise ValueError('invalid direct section range')
        if size:
            ranges.append((offset, offset + size))
        result[kind] = raw[offset:offset + size]
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError('overlapping direct sections')
    return result


def split(raw):
    binary_slots(raw)  # Qualified v2 layout and section validation.
    shared = {}
    for kind in range(11):
        _, _, offset, size = struct.unpack_from('<IIQQ', raw, 64 + kind * 24)
        shared[kind] = raw[offset:offset + size]
    bound = {kind: shared.pop(kind) for kind in RANK_SECTIONS}
    nodes = bytearray(shared[1])
    hashes = bytearray()
    for offset in range(0, len(nodes), 168):
        value = nodes[offset + 36:offset + 44] if nodes[offset + 4] == 0 else bytes(8)
        hashes.extend(value)
        if nodes[offset + 4] == 0:
            nodes[offset + 36:offset + 44] = bytes(8)
    shared[1], shared[11], bound[12] = bytes(nodes), raw[:64], bytes(hashes)
    if struct.unpack_from('<I', raw, 36)[0]:
        raise ValueError('direct templates require complete kernel attributes')
    return container(shared), container(bound)


def read_view(path):
    path = Path(path)
    if path.suffix == '.cugraph':
        raw = path.read_bytes()
        binary_slots(raw)
        result = {}
        for kind in range(11):
            _, _, offset, size = struct.unpack_from('<IIQQ', raw, 64 + kind * 24)
            result[kind] = raw[offset:offset + size]
        return struct.unpack_from('<I', raw, 16)[0], result
    descriptor = json.loads(path.read_bytes())
    if descriptor['format'] not in (1,2) or descriptor['world_size'] != 4 or descriptor['rank'] not in range(4):
        raise ValueError('unsupported direct rank descriptor')
    if path.parent.name != f"rank_{descriptor['rank']}":
        raise ValueError('rank descriptor belongs to another rank')
    parts = []
    for role in ('common', 'binding'):
        target = (path.parent / descriptor[role]).resolve()
        if not target.is_relative_to(path.parent.parent.resolve()):
            raise ValueError('direct section path escapes package')
        raw = target.read_bytes()
        if zlib.crc32(raw) != descriptor[role + '_crc32'] or sha(raw) != descriptor[role + '_sha256']:
            raise ValueError('direct template content mismatch')
        parts.append(sections(raw))
    shared, bound = parts
    count = struct.unpack_from('<I', shared[11], 16)[0]
    if len(shared[1]) != count * 168 or len(bound[12]) != count * 8:
        raise ValueError('direct node/binary identity count mismatch')
    result = {kind: (bound if kind in RANK_SECTIONS else shared)[kind] for kind in range(11)}
    if descriptor['format']==2:
        result[1]=bind_memset_nodes(result[1],descriptor['memset_bindings'])
    elif descriptor.get('memset_bindings'):
        raise ValueError('node bindings require descriptor format 2')
    return count, result


def bind_memset_nodes(nodes,bindings):
    """Small typed rank-local node fields, not a reconstructed binary archive."""
    result=bytearray(nodes)
    seen=set()
    for item in bindings:
        index=item['node']
        if type(index) is not int or index in seen or index<0 or (index+1)*168>len(nodes) or nodes[index*168+4]!=1:
            raise ValueError('invalid memset binding node')
        seen.add(index)
        p=item['params']
        if set(p)!={'dst','elementSize','height','pitch','value','width'}:
            raise ValueError('invalid memset fields')
        if any(type(v) is not int or v<0 for v in p.values()) or p['dst']==0 or p['elementSize'] not in (1,2,4):
            raise ValueError('invalid memset resource')
        struct.pack_into('<QI4xQQI4xQ',result,index*168+8,p['dst'],p['elementSize'],p['height'],p['pitch'],p['value'],p['width'])
    return bytes(result)


def kernel_records(path):
    count, view = read_view(path)
    for index in range(count):
        node = view[1][index * 168:(index + 1) * 168]
        identity, kind = struct.unpack_from('<IB', node)
        if kind != 0:
            continue
        name_offset, name_size = struct.unpack_from('<II', node, 44)
        name = view[0][name_offset:name_offset + name_size].decode()
        if 'all_reduce' not in name.lower() and 'allreduce' not in name.lower():
            continue
        offset, num_params, extra_offset, extra_size = struct.unpack_from('<IIII', node, 128)
        values = []
        for i in range(num_params):
            start, size = struct.unpack_from('<II', view[3], offset + i * 8)
            if start + size > len(view[4]):
                raise ValueError('parameter range out of bounds')
            values.append({'value_hex': view[4][start:start + size].hex()})
        params = dict(function_name=name, kernelParams=values)
        if extra_offset != 0xffffffff:
            if extra_offset + extra_size > len(view[5]):
                raise ValueError('extra argument range out of bounds')
            params['extra_argBuffer_hex'] = view[5][extra_offset:extra_offset + extra_size].hex()
        yield dict(id=identity, params=params)


def create(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('destination must be new and outside source')
    ranks = sorted(source.glob('rank_*'))
    if [r.name for r in ranks] != [f'rank_{i}' for i in range(4)]:
        raise ValueError('requires TP4')
    names = sorted(p.name for p in ranks[0].glob('graph_[0-9]*.cugraph'))
    if not names or any(sorted(p.name for p in r.glob('graph_[0-9]*.cugraph')) != names for r in ranks):
        raise ValueError('rank graph sets differ')
    destination.mkdir()
    (destination / 'templates').mkdir()
    graph_files = {name for n in names for name in (n, str(Path(n).with_suffix('.json')))}
    for rank in ranks:
        target = destination / rank.name
        target.mkdir()
        for path in rank.iterdir():
            if path.name not in graph_files:
                if not path.is_file() or path.is_symlink():
                    raise ValueError('unsupported rank auxiliary entry')
                (target / path.name).write_bytes(path.read_bytes())
    manifest = dict(format=1, capture_backed=True, semantic_bindings=False, graphs=[])
    for name in names:
        common = None
        records = []
        for i, rank in enumerate(ranks):
            raw = (rank / name).read_bytes()
            shared, bound = split(raw)
            if common is not None and common != shared:
                raise ValueError(f'rank structure/attribute mismatch: {name}')
            common = shared
            stem = Path(name).stem
            if i == 0:
                (destination / 'templates' / f'{stem}.ets').write_bytes(shared)
            (destination / rank.name / f'{stem}.erb').write_bytes(bound)
            descriptor = dict(format=1, rank=i, world_size=4,
                common=f'../templates/{stem}.ets', binding=f'{stem}.erb',
                common_crc32=zlib.crc32(shared), binding_crc32=zlib.crc32(bound),
                common_sha256=sha(shared), binding_sha256=sha(bound), source_sha256=sha(raw))
            target = destination / rank.name / f'{stem}.ert'
            target.write_text(json.dumps(descriptor) + '\n', encoding='utf-8')
            count, views = read_view(target)
            original_count, original_views = read_view(rank / name)
            assert count == original_count
            # Compare every section byte, permitting ONLY rank kernel identities.
            original_nodes = bytearray(original_views[1])
            binary_ids = sections(bound)[12]
            for j in range(count):
                if original_nodes[j * 168 + 4] == 0:
                    assert original_nodes[j * 168 + 36:j * 168 + 44] == binary_ids[j * 8:j * 8 + 8]
                    original_nodes[j * 168 + 36:j * 168 + 44] = bytes(8)
            original_views[1] = bytes(original_nodes)
            if views != original_views:
                raise ValueError('direct section view differs from source')
            records.append(descriptor['source_sha256'])
        manifest['graphs'].append(dict(name=name, sources=records, shared_sha256=sha(common)))
    (destination / 'ember-direct-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(graphs_per_rank=len(names), bytes=sum(p.stat().st_size for p in destination.rglob('*') if p.is_file()),
                full_rank_graph_files=0, capture_backed=True)
