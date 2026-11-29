"""Guard the CPU auditor against misleading equality from corrupt/lossy input."""
from pathlib import Path
import struct
import tempfile
import unittest

from experiments.audit_rank_archive_structure import read_dag


def archive(edges, version=2):
    nodes = b''.join(struct.pack('<IB163x', i, 5) for i in range(3))
    sections = [b'', nodes, b''.join(struct.pack('<IIBBBB', *e, 0) for e in edges)] + [b''] * 8
    header = struct.pack('<8s8I24x', b'CUGRAPH\0', version, 2 if edges else 0,
                         3, len(edges), 0, 11, 0, 0)
    offset, directory = 64 + 11 * 24, b''
    for i, section in enumerate(sections):
        directory += struct.pack('<IIQQ', i, 0, offset, len(section))
        offset += len(section)
    return header + directory + b''.join(sections)


class RankStructureTest(unittest.TestCase):
    def parse(self, data, nodes=None):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'graph.cugraph'
            path.write_bytes(data)
            return read_dag(path, nodes if nodes is not None else
                            [dict(id=i, type='EmptyNode') for i in range(3)])

    def test_edge_order_is_irrelevant_but_ports_type_and_multiplicity_are_not(self):
        edges = [(0, 1, 0, 0, 0), (1, 2, 1, 0, 1)]
        base = self.parse(archive(edges))['structural_sha256']
        self.assertEqual(base, self.parse(archive(edges[::-1], 3))['structural_sha256'])
        for variant in ([(0, 1, 0, 0, 0), (1, 2, 0, 0, 1)],
                        [(0, 1, 0, 0, 0), (1, 2, 1, 0, 0)], edges + [edges[0]]):
            self.assertNotEqual(base, self.parse(archive(variant))['structural_sha256'])

    def test_rejects_cycles_and_missing_endpoints(self):
        for edges in ([(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)], [(0, 3, 0, 0, 0)]):
            with self.assertRaises(ValueError):
                self.parse(archive(edges))

    def test_rejects_corrupt_ranges_counts_and_unknown_versions(self):
        good = archive([(0, 1, 0, 0, 0)])
        overlap = bytearray(good)
        struct.pack_into('<Q', overlap, 64 + 2 * 24 + 8, 64 + 11 * 24)
        wrong_count = bytearray(good)
        struct.pack_into('<I', wrong_count, 20, 2)
        for bad in (good[:40], good[:-1], overlap, wrong_count, archive([], 9)):
            with self.assertRaises(ValueError):
                self.parse(bad)

    def test_rejects_json_binary_identity_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'identities differ'):
            self.parse(archive([]), [dict(id=i, type='KernelNode') for i in range(3)])


if __name__ == '__main__':
    unittest.main()
