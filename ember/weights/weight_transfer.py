"""Compile packed weight reads at SAVE. Only relative byte offsets cross processes."""
from hashlib import sha256
import json
import struct

# Little-endian uint64 fields shared with PlannedRead in transfer.cpp.
READ = struct.Struct('<9Q')
SLOT_BYTES = 64 << 20


def _ranges(params, source, ops, views):
    files = {key: (i, size) for i, (key, size, _) in enumerate(source['shards'])}
    ranges = []
    for key, start, name, offset, rows, width, pitch, pad, pair in ops:
        index, size = files[key]
        param = params[name]
        dst = views[name]['offset'] + offset
        span = (rows - 1) * pitch + (pitch if pair else width) if rows else 0
        length = rows * width
        if (min(start, offset, rows, pad) < 0 or min(pitch, width) <= 0
                or start + span > size or offset + length + pad > param.nbytes
                or not param.is_contiguous() or (not pair and pitch < width)):
            raise ValueError('weight transfer outside source or destination')
        partner = gate = 0
        if pair:
            (other, limit), gate = files[pair[0]], pair[1]
            if width != 2 * pitch or gate < 0 or gate + span > limit:
                raise ValueError('invalid weight transfer pair')
            partner = other + 1
        if length:
            # Linear reads may cross tensor boundaries. Column shards and
            # alternating expert tiles must break on complete rows.
            if width == pitch:
                width = pitch = 1
            ranges.append([dst, length, width, pitch, index, start, partner, gate])
        if pad:
            ranges.append([dst + length, pad, 0, 0, 0, 0, 0, 0])
    merged = []
    for r in sorted(ranges):
        if merged:
            last = merged[-1]
            end = last[0] + last[1]
            if r[0] < end:
                raise ValueError('overlapping packed weight writes')
            if (r[0] == end and r[2] == last[2] == 1 and r[4] == last[4]
                    and r[5] == last[5] + last[1]):
                last[1] += r[1]
                continue
        merged.append(r)
    return merged


def compile_reads(ranges, capacity):
    records = []
    used = end = 0
    for dst, length, width, pitch, index, start, partner, gate in ranges:
        if width > capacity:
            raise ValueError('weight row exceeds planned slot')
        if not width or dst != end:
            used = 0
        if not width:
            records.append([dst, length, 0, 0, 0, 0, 0, 0, 0])
            continue
        while length:
            if capacity - used < width:
                used = 0
            count = min(length, (capacity - used) // width * width)
            if used:
                records[-1][-1] = 0
            used += count
            records.append([dst, count, width, pitch, index, start, partner, gate, used])
            dst += count
            length -= count
            start += count // width * pitch
            if partner:
                gate += count // width * pitch
        end = dst
    return records


def write_plan(archive, layout, index, capacity=SLOT_BYTES):
    ranges = _ranges(index.params, index.source, index.ops, layout.views)
    records = compile_reads(ranges, capacity)
    header = [1, *index.schema[:2], index.source, layout.views, capacity, len(index.ops)]
    data = json.dumps(header, separators=(',', ':')).encode() + b'\n' + b''.join(
        READ.pack(*row) for row in records)
    (archive / 'weight-transfer.bin').write_bytes(data)
    return dict(sha256=sha256(data).hexdigest(), bytes=len(data), ranges=len(ranges),
                fragments=len(records), chunks=sum(bool(row[-1]) for row in records))
