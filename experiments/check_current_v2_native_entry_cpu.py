"""CPU-only fail-closed smoke for the isolated Foundry direct v2 entry.

The historical representative file is only a format fixture. The final
function is deliberately absent, so no CUDA call should be reached.
"""
from pathlib import Path
import struct
import sys


def check(path: Path):
    from foundry import ops

    image = path.read_bytes()
    count = struct.unpack_from('<I', image, 16)[0]
    strings = struct.unpack_from('<Q', image, 64 + 0 * 24 + 8)[0]
    nodes = struct.unpack_from('<Q', image, 64 + 1 * 24 + 8)[0]
    hashes, records, handles = [], [], {}
    for index in range(count):
        start = nodes + index * 168
        node_id, kind = struct.unpack_from('<IB', image, start)
        if kind == 0:
            crc, offset, length = struct.unpack_from('<QII', image, start + 36)
            symbol = image[strings + offset:strings + offset + length].decode()
            hashes.append(crc)
            handle = handles.setdefault((crc, symbol), len(handles) + 1)
            records.append((node_id, crc, symbol, 'a' * 64,
                            handle, False, object()))
        else:
            hashes.append(0)

    last_key = (records[-1][1], records[-1][2])
    incomplete = tuple(row for row in records
                       if (row[1], row[2]) != last_key)

    class Owner:
        def native_payload(self):
            return image, tuple(hashes), incomplete

        def require_live(self):
            return None

    try:
        ops.build_current_v2_graph(Owner(), (1, 0), 62688067584)
    except ValueError as error:
        if 'missing current CUDA function at node' not in str(error):
            raise
        print('native preflight rejected missing current function without CUDA build:', error)
        return
    raise AssertionError('native entry accepted a graph with a missing current function')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
