import json
from pathlib import Path
import struct
import tempfile
import unittest

from ember.research.foundry_template_archive import join_binary, materialize, pack, split_binary


def binary(rank):
    node = bytearray(struct.pack('<IB163x', 0, 0))
    struct.pack_into('<Q', node, 36, 123 + rank)
    sections = [b'kernel\0', bytes(node), b'', b'', bytes([rank]) * 16, b'', b'', b'', b'{}',
                json.dumps({'device_index': rank}).encode(), b'kernel']
    header = struct.pack('<8s8I24x', b'CUGRAPH\0', 2, 0, 1, 0, 0, 11, 1, 0)
    offset, directory = 328, b''
    for kind, data in enumerate(sections):
        directory += struct.pack('<IIQQ', kind, 0, offset, len(data))
        offset += len(data)
    return header + directory + b''.join(sections)


class FoundryTemplateArchiveTest(unittest.TestCase):
    def test_binary_round_trip_preserves_rank_identities_and_opaque_bytes(self):
        common, slots, _ = split_binary(binary(0))
        for rank in range(4):
            other, other_slots, payload = split_binary(binary(rank))
            self.assertEqual(common, other)
            self.assertEqual(slots, other_slots)
            self.assertEqual(join_binary(common, slots, payload), binary(rank))
        with self.assertRaises(ValueError):
            join_binary(common, slots, b'')
        damaged = bytearray(binary(0))
        struct.pack_into('<Q', damaged, 64 + 2 * 24 + 8, 1)
        with self.assertRaises(ValueError):
            split_binary(damaged)

    def test_baseline_and_template_materialize_identical_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            for rank in range(4):
                folder = source / f'rank_{rank}'
                folder.mkdir(parents=True)
                (folder / 'graph_0.json').write_text(json.dumps({'nodes': [{'id': 0, 'value': rank}], 'output': rank}))
                (folder / 'graph_0.cugraph').write_bytes(binary(rank))
                (folder / 'kernel.img').write_bytes(b'unchanged kernel')
            outputs = []
            for mode in ('baseline', 'template'):
                package, target = root / mode, root / f'{mode}-out'
                pack(source, package, mode, 'zlib')
                materialize(package, target)
                outputs.append({p.relative_to(target).as_posix(): p.read_bytes() for p in target.rglob('*') if p.is_file()})
                with self.assertRaises(ValueError):
                    materialize(package, target)
            self.assertEqual(outputs[0], outputs[1])
            for rank in range(4):
                self.assertEqual(outputs[1][f'rank_{rank}/graph_0.cugraph'], binary(rank))
            manifest = json.loads((root / 'template/manifest.json').read_text())
            manifest['graphs'][0]['bindings'][1]['sha256'] = '0' * 64
            (root / 'template/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'binary identity'):
                materialize(root / 'template', root / 'bad-out')

    def test_shared_attributes_must_actually_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            for rank in range(4):
                folder = source / f'rank_{rank}'
                folder.mkdir(parents=True)
                (folder / 'graph_0.json').write_text('{}')
                data = bytearray(binary(rank))
                if rank == 1:
                    # Block dimensions in node descriptor are NOT rank binding slots.
                    data[328 + 7 + 8] = 1
                (folder / 'graph_0.cugraph').write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'structure/attribute'):
                pack(source, root / 'package', codec='zlib')


if __name__ == '__main__':
    unittest.main()
