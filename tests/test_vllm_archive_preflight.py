import json
from pathlib import Path
import tempfile
import unittest

from experiments.vllm_archive_preflight import audit_rank, check_load_config


class VllmArchivePreflightTest(unittest.TestCase):
    def graph(self, root, index, batch, allocated=0):
        record = dict(allocator_events=dict(start_base_addr=4096, events=(
            [dict(type='alloc', size=allocated, ptr=4096)] if allocated else [])),
            nodes=[dict(type='KernelNode')], output_tensors={})
        (root / f'graph_{index}_FULL_t{batch}_r{batch}_UX_pcN.json').write_text(json.dumps(record))

    def test_shadowed_allocation_and_last_selected_graph(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.graph(root, 0, 8, 33554432)
            self.graph(root, 2, 8)
            result = audit_rank(root)
            self.assertFalse(result['unambiguous'])
            duplicate = result['duplicate_identifiers'][0]
            self.assertEqual(duplicate['selected_file'], 'graph_2_FULL_t8_r8_UX_pcN.json')
            self.assertEqual(duplicate['shadowed_alloc_bytes'], 33554432)

    def test_load_requires_metadata_and_rejects_ambiguous_rank(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); rank = root / 'rank_0'; rank.mkdir()
            config = root / 'load.toml'
            config.write_text('mode = "load"\nworkspace_root = ' + json.dumps(root.as_posix()))
            self.graph(rank, 0, 8)
            with self.assertRaisesRegex(ValueError, 'missing warmup'):
                check_load_config(config)
            (root / 'warmup_state.json').write_text('{}')
            self.assertTrue(check_load_config(config)[0]['unambiguous'])
            self.graph(rank, 1, 8)
            with self.assertRaisesRegex(ValueError, 'SAVE-pass-2'):
                check_load_config(config)


if __name__ == '__main__':
    unittest.main()
