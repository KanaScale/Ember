"""Prevent same-version Foundry build mismatches before archive CUDA loading."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ember.graphs.persistence import foundry_runtime_identity, prepare_foundry, validate_ember_archive_runtime


class ArchiveIdentityTest(unittest.TestCase):
    def package(self, root):
        root.mkdir()
        for name in ('__init__.py', 'graph.py', 'libcuda_hook.so', 'ops.abi3.so'):
            (root / name).write_bytes(name.encode())
        return root

    def test_current_loader_layout_includes_python_and_native_library(self):
        with tempfile.TemporaryDirectory() as d, patch(
                'ember.graphs.persistence.importlib.metadata.version', return_value='0.1.0rc5'):
            root = self.package(Path(d) / 'foundry')
            (root / 'ops.abi3.so').rename(root / 'libfoundry_ops.so')
            (root / 'ops.py').write_text('loader wrapper')
            (root / '_loader.py').write_text('library loader')
            identity = foundry_runtime_identity(root)
            self.assertIn('libfoundry_ops.so', identity['files'])
            self.assertIn('ops.py', identity['files'])
            (root / '_loader.py').write_text('changed loader')
            self.assertNotEqual(identity, foundry_runtime_identity(root))

    def test_location_independent_but_same_version_binary_change_is_detected(self):
        with tempfile.TemporaryDirectory() as d, patch(
                'ember.graphs.persistence.importlib.metadata.version', return_value='0.1.0rc5'):
            root = Path(d)
            a = self.package(root / 'a')
            b = root / 'b'
            shutil.copytree(a, b)
            identity = foundry_runtime_identity(a)
            self.assertEqual(identity, foundry_runtime_identity(b))
            for name in ('graph.py', 'ops.abi3.so', 'libcuda_hook.so'):
                original = (b / name).read_bytes()
                (b / name).write_bytes(original + b' changed')
                self.assertNotEqual(identity, foundry_runtime_identity(b))
                (b / name).write_bytes(original)
            (b / 'ops.other.so').write_bytes(b'ambiguous')
            with self.assertRaisesRegex(RuntimeError, 'one Foundry native extension'):
                foundry_runtime_identity(b)

    def test_legacy_and_missing_identity_fail_without_guessing_current_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(validate_ember_archive_runtime(root, required=False))
            with patch('ember.graphs.persistence.foundry_runtime_identity') as identify:
                for record in ({'format_version': 1}, {'format_version': 2},
                               {'format_version': 9, 'runtime_identity': {}}):
                    (root / 'ember.json').write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError, 'new SAVE'):
                        validate_ember_archive_runtime(root)
                identify.assert_not_called()

    def test_build_mismatch_precedes_cuda_binary_import(self):
        calls = []
        fake = SimpleNamespace(ops=SimpleNamespace(
            set_skip_fatbin_processing=lambda _: calls.append('skip'),
            load_cuda_modules_and_libraries=lambda _: calls.append('load')))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            saved = {'schema_version': 1, 'foundry_version': '0.1.0rc5', 'files': {'ops.abi3.so': 'old'}}
            record = {'format_version': 2, 'runtime_identity': saved}
            (root / 'ember.json').write_text(json.dumps(record))
            with patch('ember.graphs.persistence.foundry_runtime_identity', return_value=saved):
                self.assertEqual(validate_ember_archive_runtime(root), record)
            current = {**saved, 'files': {'ops.abi3.so': 'new'}}
            with patch('ember.graphs.persistence.foundry_runtime_identity', return_value=current), patch.dict(
                    sys.modules, {'foundry': fake, 'torch': SimpleNamespace()}):
                with self.assertRaisesRegex(ValueError, 'Foundry build differs'):
                    prepare_foundry('load', str(root), 4096, '1GB')
            self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
