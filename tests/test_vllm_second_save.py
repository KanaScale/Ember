import copy
import hashlib
import json
from pathlib import Path
import tempfile
import tomllib
import unittest

from experiments.prepare_vllm_second_save import prepare
from experiments.vllm_archive_preflight import check_load_config


class SecondSaveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'pass1'
        self.source.mkdir()
        self.seed = dict(vllm_version='test', timestamp='test', cuda_version='test',
                         gpu_name='test', gpu_total_memory=1024, available_gpu_memory=[512],
                         num_gpu_blocks=8, num_cpu_blocks=0, gpu_memory_utilization=0.2,
                         final_alloc_offset=256)
        self.seed_path = self.source / 'warmup_state.json'
        self.seed_path.write_text(json.dumps(self.seed))
        (self.source / 'graph_old.json').write_text('old graph must not be copied')
        self.config = self.root / 'source.toml'
        self.config.write_text('mode = "save"\nbase_addr = 0x400000000000\nregion_size = "32GB"\n'
                               f'workspace_root = {json.dumps(str(self.source))}\n'
                               'scratch_space_size = "4096MB"\n')
        self.output = self.root / 'pass2'

    def test_only_seed_is_copied_and_preparation_is_not_load_ready(self):
        original = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        report = prepare(self.config, self.output)
        self.assertEqual(list((self.output / 'archive').iterdir()),
                         [self.output / 'archive/warmup_state.json'])
        self.assertFalse(report['ready_for_load'])
        self.assertEqual(report['warmup_state_sha256'], hashlib.sha256(self.seed_path.read_bytes()).hexdigest())
        for path, data in original.items():
            self.assertEqual(path.read_bytes(), data)
        for mode in ('save', 'load'):
            expected = tomllib.loads(self.config.read_text())
            expected.update(mode=mode, workspace_root=str(self.output.resolve() / 'archive'))
            self.assertEqual(tomllib.loads((self.output / f'{mode}.toml').read_text()), expected)
        with self.assertRaisesRegex(ValueError, 'missing warmup state or rank archives'):
            check_load_config(self.output / 'load.toml')
        with self.assertRaises(FileExistsError):
            prepare(self.config, self.output)

    def test_bad_capacity_seeds_fail_before_creating_output(self):
        for key, value in [('num_gpu_blocks', 0), ('num_gpu_blocks', True),
                           ('available_gpu_memory', []), ('available_gpu_memory', [10, 20]),
                           ('gpu_memory_utilization', 2), ('final_alloc_offset', -1)]:
            with self.subTest(key=key, value=value):
                seed = copy.deepcopy(self.seed)
                seed[key] = value
                self.seed_path.write_text(json.dumps(seed))
                with self.assertRaises(ValueError):
                    prepare(self.config, self.output)
                self.assertFalse(self.output.exists())
        self.seed_path.unlink()
        with self.assertRaises(FileNotFoundError):
            prepare(self.config, self.output)
        self.assertFalse(self.output.exists())

    def test_wrong_config_or_source_destination_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside the source archive'):
            prepare(self.config, self.source / 'nested')
        self.assertFalse((self.source / 'nested').exists())
        content = self.config.read_text()
        for changed in (content.replace('"save"', '"load"'), content + 'unknown = true\n'):
            self.config.write_text(changed)
            with self.assertRaises(ValueError):
                prepare(self.config, self.output)
            self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
