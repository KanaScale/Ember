"""CPU qualification of the fixed Foundry v2 representative structure slice."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from ember.research.representative_graph_source import read_representative_graph


def binary(*, edges=((0, 1, 1, 0, 1),), flags=0x22):
    kernel = bytearray(168)
    struct.pack_into('<IB', kernel, 0, 0, 0)
    struct.pack_into('<7I', kernel, 8, 1, 1, 1, 1, 1, 1, 0)
    struct.pack_into('<II', kernel, 44, 0, 6)  # "kernel\0"
    struct.pack_into('<4I', kernel, 128, 0, 1, 0xffffffff, 0)
    event = bytearray(168)
    struct.pack_into('<IB', event, 0, 1, 3)
    struct.pack_into('<iI', event, 8, 0, 2)
    edge_data = b''.join(struct.pack('<IIBBBB', *edge, 0) for edge in edges)
    parts = [b'kernel\0', bytes(kernel + event), edge_data,
             struct.pack('<II', 0, 8), bytes(8), b'', b'', b'', b'', b'', b'']
    header = struct.pack('<8s8I24s', b'CUGRAPH\0', 2, flags, 2, len(edges), 0, 11, 1, 0, bytes(24))
    offset, directory, body = 328, bytearray(), bytearray()
    for i, part in enumerate(parts):
        directory += struct.pack('<IIQQ', i, 0, offset, len(part))
        body += part
        body += bytes((-len(part)) % 8)
        offset += len(part) + (-len(part)) % 8
    return bytes(header + directory + body)


class RepresentativeSourceTest(unittest.TestCase):
    def parse(self, data, *, rank=0, directory='rank_0'):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / directory
            source.mkdir()
            path = source / 'graph.cugraph'
            path.write_bytes(data)
            return read_representative_graph(path, representative_rank=rank)

    def test_keeps_structure_without_captured_binding_values(self):
        graph = self.parse(binary())
        self.assertEqual([(n.id, n.kind) for n in graph.nodes], [(0, 0), (1, 3)])
        self.assertEqual([(e.from_port, e.to_port, e.edge_type) for e in graph.edges], [(1, 0, 1)])
        summary = graph.summary()
        self.assertEqual((summary['node_count'], summary['edge_count'], summary['pdl_edge_count']), (2, 1, 1))
        self.assertIn('allocator/VMM', ' '.join(summary['requires_local']))
        self.assertFalse(hasattr(graph, 'raw'))
        self.assertNotIn('binary_hash', repr(graph))
        changed = bytearray(binary())
        struct.pack_into('<Q', changed, 328 + 8 + 36, 0x1234567890abcdef)
        other = self.parse(bytes(changed))
        self.assertEqual(graph.structural_sha256, other.structural_sha256)
        self.assertNotEqual(graph.source_sha256, other.source_sha256)

    def test_rejects_header_flags_sections_and_incomplete_attributes(self):
        good = binary()
        cases = []
        for index, value in ((8, 1), (12, 0x62), (12, 2), (36, 1), (28, 12)):
            bad = bytearray(good)
            struct.pack_into('<I', bad, index, value)
            cases.append(bytes(bad))
        bad = bytearray(good)
        struct.pack_into('<Q', bad, 64 + 2 * 24 + 8, 328)  # overlap/order
        cases.extend((bytes(bad), good[:-1], good + b'\0'))
        for case in cases:
            with self.subTest(case=cases.index(case)), self.assertRaises(ValueError):
                self.parse(case)

    def test_rejects_missing_dag_unknown_pdl_and_bad_endpoints(self):
        for case in (binary(edges=(), flags=0x20),
                     binary(edges=((0, 1, 3, 0, 1),)),
                     binary(edges=((0, 2, 0, 0, 0),)),
                     binary(edges=((0, 1, 0, 0, 0), (1, 0, 0, 0, 0)))):
            with self.assertRaises(ValueError):
                self.parse(case)

    def test_rejects_bad_node_attribute_and_argument_bounds(self):
        good = binary()
        node_offset = 328 + 8  # string section padded to eight bytes
        cases = []
        for at, fmt, value in ((node_offset + 4, '<B', 7),
                               (node_offset + 76, '<I', 0x200),
                               (node_offset + 144, '<B', 4),
                               (node_offset + 145, '<B', 1),
                               (node_offset + 150, '<B', 1),
                               (node_offset + 128, '<I', 9999),
                               (node_offset + 44, '<I', 9999)):
            bad = bytearray(good)
            struct.pack_into(fmt, bad, at, value)
            cases.append(bytes(bad))
        for case in cases:
            with self.assertRaises(ValueError):
                self.parse(case)

    def test_explicit_rank_and_no_json_fallback(self):
        with self.assertRaisesRegex(ValueError, 'wrong representative'):
            self.parse(binary(), rank=1)
        with tempfile.TemporaryDirectory() as root:
            json_path = Path(root) / 'graph.json'
            json_path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'explicit .cugraph'):
                read_representative_graph(json_path, representative_rank=0)

    def test_fixed_real_oracle_has_member_binary_edges_when_json_omits_them(self):
        path = Path(__file__).resolve().parents[1] / 'experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json'
        oracle = json.loads(path.read_text())
        self.assertEqual(oracle['source_role'], 'capture oracle only; not a deployable template')
        self.assertEqual(oracle['json_member_omissions'], [55] * 4)
        self.assertEqual(oracle['total_binary_edges'], [72067] * 4)
        omitted = [rank for graph in oracle['graphs'] for rank in graph['ranks']
                   if rank['json_omits_edges']]
        self.assertTrue(omitted)
        self.assertTrue(all(item['json_edges'] == 0 and item['binary_edges'] > 0 for item in omitted))


if __name__ == '__main__':
    unittest.main()
