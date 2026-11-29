from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from experiments import sglang_source_preflight as p


class SourcePreflightTest(unittest.TestCase):
    def fixture(self, root):
        sglang, foundry = root / 'sglang', root / 'foundry'
        sglang.mkdir()
        foundry.mkdir()
        for name in (p.COMMUNICATOR, 'srt/managers/tp_worker.py',
                     'srt/model_executor/runner_backend/full_cuda_graph_backend.py'):
            file = sglang / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'qualified sglang source')
        for name in (*p.FOUNDRY_FILES, 'integration/sglang/hooks.py'):
            file = foundry / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'qualified foundry source')
        return sglang, foundry

    def test_actual_commit_mismatch_fails_before_file_inspection(self):
        with patch.object(p, 'git', return_value='wrong'):
            with self.assertRaisesRegex(ValueError, 'actual SGLang commit'):
                p.inspect_sources(Path('absent'), Path('absent'), p.SGLANG_COMMIT)

    def test_probe_rejects_changed_source_binary_or_wrong_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            s, f = self.fixture(Path(d))
            expected = {name: p.sha(f / name) for name in p.FOUNDRY_FILES}
            hooks = {'push': p.sha(f / 'integration/sglang/hooks.py'), 'tp4-pull': 'other'}
            with patch.object(p, 'git', return_value=p.SGLANG_COMMIT), patch.object(
                    p, 'FOUNDRY_FILES', expected), patch.object(p, 'HOOKS_SHA', hooks), patch.object(
                    p, 'COMMUNICATOR_SHA', p.sha(s / p.COMMUNICATOR)):
                result = p.inspect_sources(s, f, p.SGLANG_COMMIT, 'push')
                self.assertEqual(result['actual_sglang_commit'], p.SGLANG_COMMIT)
                with self.assertRaisesRegex(ValueError, 'wrong probe overlay'):
                    p.inspect_sources(s, f, p.SGLANG_COMMIT, 'tp4-pull')
                for file in (f / 'graph.py', next(f.glob('ops*.so')), s / p.COMMUNICATOR):
                    original = file.read_bytes()
                    file.write_bytes(original + b' modified')
                    with self.assertRaises(ValueError):
                        p.inspect_sources(s, f, p.SGLANG_COMMIT, 'push')
                    file.write_bytes(original)

    def test_package_resolution_does_not_execute_package(self):
        with tempfile.TemporaryDirectory() as d:
            package = Path(d) / 'ember_test_no_import'
            package.mkdir()
            (package / '__init__.py').write_text('raise RuntimeError("must not execute")')
            with patch('sys.path', [d]):
                self.assertEqual(p.package_root('ember_test_no_import'), package.resolve())

    def test_candidate_manifest_checks_every_selected_binary_and_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s, f = self.fixture(root)
            extra = ['integration/sglang/graph_ops.py', 'integration/sglang/archive_check.py', 'libcuda_hook.so']
            for name in extra:
                (f/name).write_bytes(b'candidate adapter')
            base = {name:p.sha(f/name) for name in p.FOUNDRY_FILES}
            expected = {**base, 'integration/sglang/hooks.py':p.sha(f/'integration/sglang/hooks.py'),
                        **{name:p.sha(f/name) for name in extra}}
            manifest = root/'candidate.json'
            manifest.write_text(json.dumps(dict(kind='ember-direct-template-candidate-v1', foundry_files=expected)))
            with patch.object(p,'git',return_value=p.SGLANG_COMMIT), patch.object(p,'FOUNDRY_FILES',base), patch.object(
                    p,'HOOKS_SHA',{'tp4-pull':expected['integration/sglang/hooks.py']}), patch.object(
                    p,'COMMUNICATOR_SHA',p.sha(s/p.COMMUNICATOR)):
                p.inspect_sources(s,f,p.SGLANG_COMMIT,'tp4-pull',manifest)
                for name in extra + ['ops.cpython-312-x86_64-linux-gnu.so']:
                    file=f/name
                    raw=file.read_bytes()
                    file.write_bytes(raw+b'changed')
                    with self.assertRaisesRegex(ValueError,'unqualified Foundry'):
                        p.inspect_sources(s,f,p.SGLANG_COMMIT,'tp4-pull',manifest)
                    file.write_bytes(raw)
                expected.pop('libcuda_hook.so')
                manifest.write_text(json.dumps(dict(kind='ember-direct-template-candidate-v1',foundry_files=expected)))
                with self.assertRaisesRegex(ValueError,'incomplete'):
                    p.inspect_sources(s,f,p.SGLANG_COMMIT,'tp4-pull',manifest)


if __name__ == '__main__':
    unittest.main()
