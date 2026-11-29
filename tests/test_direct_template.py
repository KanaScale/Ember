import json
from pathlib import Path
import tempfile
import unittest
from ember.direct_template import create, read_view, sections, split
from tests.test_foundry_template_archive import binary


class DirectTemplateTest(unittest.TestCase):
    def test_rank_sections_and_kernel_identity_remain_separate(self):
        shared, bound = split(binary(0))
        for rank in range(4):
            common, binding = split(binary(rank))
            self.assertEqual(common, shared)
            self.assertEqual(int.from_bytes(sections(binding)[12], 'little'), 123 + rank)
            self.assertEqual(sections(common)[1][36:44], bytes(8))
            self.assertEqual(sections(common)[4], b'')
            self.assertEqual(sections(binding)[1], b'')

    def test_no_full_graph_files_and_corrupt_binding_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for rank in range(4):
                folder = root / 'source' / f'rank_{rank}'
                folder.mkdir(parents=True)
                (folder / 'graph_0.cugraph').write_bytes(binary(rank))
                (folder / 'graph_0.json').write_text('{"nodes": []}')
                (folder / 'region_layout.json').write_text('{}')
            result = create(root / 'source', root / 'direct')
            self.assertEqual(result['full_rank_graph_files'], 0)
            self.assertFalse(list((root / 'direct').rglob('*.cugraph')))
            self.assertFalse(list((root / 'direct').rglob('graph_0.json')))
            descriptor = root / 'direct/rank_1/graph_0.ert'
            count, views = read_view(descriptor)
            self.assertEqual(count, 1)
            self.assertEqual(views[4], bytes([1]) * 16)
            raw = json.loads(descriptor.read_text())
            raw['rank'] = 2
            descriptor.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'another rank'):
                read_view(descriptor)
            raw['rank'] = 1
            descriptor.write_text(json.dumps(raw))
            binding = descriptor.with_suffix('.erb')
            binding.write_bytes(binding.read_bytes() + b'corrupt')
            with self.assertRaisesRegex(ValueError, 'content mismatch'):
                read_view(descriptor)


if __name__ == '__main__':
    unittest.main()
