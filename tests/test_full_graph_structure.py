import json
from pathlib import Path
import tempfile
import unittest

from experiments.audit_full_graph_structure import audit, graph_record
from tests.test_foundry_template_archive import binary


class FullGraphStructureTest(unittest.TestCase):
    def test_json_may_omit_edges_but_binary_must_be_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rank in range(4):
                target = root/f'rank_{rank}'
                target.mkdir()
                (target/'graph_0.cugraph').write_bytes(binary(rank))
                (target/'graph_0.json').write_text(json.dumps({'nodes': [{}], 'dependencies': []}))
            result = audit(root)
            self.assertEqual(result['graph_count'], 1)
            self.assertEqual(result['json_member_omissions'], [0]*4)
            self.assertEqual(result['total_binary_edges'], [0]*4)
            target = root/'rank_0/graph_0.json'
            target.write_text(json.dumps({'nodes': [{}, {}]}))
            with self.assertRaisesRegex(ValueError, 'node count'):
                graph_record(target.with_suffix('.cugraph'))


if __name__ == '__main__':
    unittest.main()
