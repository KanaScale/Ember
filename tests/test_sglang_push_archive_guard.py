"""Reject incompatible saved communication before graph replay."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from experiments.inspect_sglang_push_archive import validate_rank_archive


class PushArchiveGuardTest(unittest.TestCase):
    observation = dict(rank=0, slots=[100, 200], epoch=300, slot_bytes=4096)

    def write_graph(self, root, name="all_reduce_1shot_push_kernelLj2E", epoch=300):
        blob = struct.pack('<QQIIQQQQI4x', 10, 20, 16, 0, 100, 200, epoch, 0, 4096)
        (root / 'graph_0.json').write_text(json.dumps({'nodes': [{'params': {
            'function_name': name, 'kernelParams': [{'value_hex': blob.hex()}]}}]}))

    def test_accepts_matching_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_graph(root)
            (root / 'graph_manifest.json').write_text('{}')
            self.assertEqual(validate_rank_archive(root, self.observation),
                             dict(graph_count=1, push_node_count=1))

    def test_rejects_stale_epoch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_graph(root, epoch=301)
            with self.assertRaisesRegex(ValueError, 'workspace mismatch'):
                validate_rank_archive(root, self.observation)

    def test_rejects_pull_and_wrong_tp(self):
        for name in ('all_reduce_1shot_pull_kernelLj2E',
                     'all_reduce_1shot_push_kernelLj4E'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.write_graph(root, name=name)
                with self.assertRaisesRegex(ValueError, 'not a verified TP2 push'):
                    validate_rank_archive(root, self.observation)

    def test_rejects_empty_and_nonpush_graph(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, 'no graph JSON'):
                validate_rank_archive(root, self.observation)
            self.write_graph(root, name='matmul')
            with self.assertRaisesRegex(ValueError, 'no verified push'):
                validate_rank_archive(root, self.observation)


if __name__ == '__main__':
    unittest.main()
