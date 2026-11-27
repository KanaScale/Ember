"""Verify archive accounting on small synthetic files."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.archive_inventory import inspect_archive


class ArchiveInventoryTests(unittest.TestCase):
    def test_counts_files_bytes_and_graph_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp)
            (archive / "fatbin_image_packed.img").write_bytes(b"a" * 10)
            (archive / "graph_0_decode_1.json").write_text(json.dumps({
                "nodes": [{}, {}], "dependencies": [[0, 1]],
            }))
            (archive / "graph_manifest.json").write_text(json.dumps({
                "topology_groups": [{}],
            }))
            (archive / "ember.json").write_text(json.dumps({
                "compatibility": {"attention_backend": "flashinfer", "max_batch": 4},
            }))
            result = inspect_archive(archive)
            self.assertEqual(result["total_bytes"], sum(
                item["bytes"] for item in result["files"]
            ))
            self.assertEqual(result["categories"]["kernel_image"]["bytes"], 10)
            self.assertEqual(result["graphs"], [{
                "name": "graph_0_decode_1.json", "batch_bucket": 1,
                "nodes": 2, "dependencies": 1,
            }])
            self.assertEqual(result["topology_groups"], 1)
            self.assertEqual(result["compatibility"], {
                "attention_backend": "flashinfer", "max_batch": 4,
            })
            self.assertAlmostEqual(sum(
                category["share"] for category in result["categories"].values()
            ), 1.0)


if __name__ == "__main__":
    unittest.main()
