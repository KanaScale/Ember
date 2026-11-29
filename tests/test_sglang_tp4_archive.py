import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from experiments.inspect_sglang_tp4_archive import inspect_rank, argument_blob


FIXTURE = Path(__file__).parent / 'fixtures/sglang-tp4-archive'


class TP4ArchiveTest(unittest.TestCase):
    def test_rejects_unverified_dtype_and_non_graph_pull(self):
        for index, old, new in ((0, 'Lb1E', 'Lb0E'),
                                (0, '__nv_bfloat16', '__half'),
                                (1, '__nv_bfloat16', '__half')):
            with self.subTest(index=index, change=new), tempfile.TemporaryDirectory() as d:
                root = Path(d) / 'archive'
                shutil.copytree(FIXTURE, root)
                path = root / 'graph_0.json'
                graph = json.loads(path.read_text())
                params = graph['nodes'][index]['params']
                params['function_name'] = params['function_name'].replace(old, new)
                path.write_text(json.dumps(graph))
                with self.assertRaisesRegex(ValueError, 'unverified captured collective'):
                    inspect_rank(root)

    def test_real_save_nodes_match_registered_inputs(self):
        result = inspect_rank(FIXTURE)
        self.assertTrue(result['all_matched'])
        self.assertEqual(result['registered_rows'], result['pull_node_count'])

    def test_rejects_unregistered_row_and_stale_input(self):
        for byte_offset in (0, 16):  # output/local input, table row pointer
            with self.subTest(byte_offset=byte_offset), tempfile.TemporaryDirectory() as d:
                root = Path(d) / 'archive'
                shutil.copytree(FIXTURE, root)
                path = root / 'graph_0.json'
                graph = json.loads(path.read_text())
                params = graph['nodes'][0]['params']
                raw = bytearray(argument_blob(params))
                value = struct.unpack_from('<Q', raw, byte_offset)[0]
                struct.pack_into('<Q', raw, byte_offset, value + 32)
                if len(params.get('kernelParams', [])) == 1:
                    params['kernelParams'][0]['value_hex'] = raw.hex()
                else:
                    params['extra_argBuffer_hex'] = raw.hex()
                path.write_text(json.dumps(graph))
                with self.assertRaises(ValueError):
                    inspect_rank(root)

    def test_rejects_incomplete_registration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'archive'
            shutil.copytree(FIXTURE, root)
            path = root / 'ember-tp4-pull-observation.json'
            record = json.loads(path.read_text())
            record['calls'][0]['completed'] = False
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'registration history'):
                inspect_rank(root)
