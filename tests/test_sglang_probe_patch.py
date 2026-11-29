import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.prepare_foundry_custom_ar_probe import prepare


class ProbePatchTest(unittest.TestCase):
    def sources(self, root):
        sources = {
            'pins.py': b'import os\npins = [\n        "disable_custom_all_reduce",\n        True,\n        "enable_torch_symm_mem",\n        True,\n]\n',
            'hooks.py': b'def capture_scope(phase, req_slots, kind, inner):\n    _scope = (phase, req_slots, kind)\n    try:\n        with inner:\n            yield\n    finally:\n        pass\n',
        }
        for name, raw in sources.items():
            (root / name).write_bytes(raw)
        return sources, {name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()}

    def test_patch_restore_and_reject_unrelated_edits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sources, hashes = self.sources(root)
            with patch('experiments.prepare_foundry_custom_ar_probe.HASHES', hashes):
                prepare(root, apply=True)
                patched = (root / 'pins.py').read_bytes()
                (root / 'pins.py').write_bytes(patched + b'# another edit\n')
                with self.assertRaisesRegex(ValueError, 'other changes'):
                    prepare(root, apply=False, restore=True)
                self.assertTrue((root / 'hooks.py.ember-original').exists())
                (root / 'pins.py').write_bytes(patched)
                prepare(root, apply=False, restore=True)
                for name, raw in sources.items():
                    self.assertEqual((root / name).read_bytes(), raw)
                    self.assertFalse((root / (name + '.ember-original')).exists())

    def test_tp4_overlay_cannot_be_restored_as_tp2_patch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sources, hashes = self.sources(root)
            with patch('experiments.prepare_foundry_custom_ar_probe.HASHES', hashes):
                prepare(root, apply=True, probe_kind='tp4-pull')
                with self.assertRaisesRegex(ValueError, 'other changes'):
                    prepare(root, apply=False, restore=True)
                prepare(root, apply=False, restore=True, probe_kind='tp4-pull')
                self.assertEqual((root / 'hooks.py').read_bytes(), sources['hooks.py'])


if __name__ == '__main__':
    unittest.main()
