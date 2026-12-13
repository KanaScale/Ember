from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ember.execution.flashinfer_aot import _mapped, stage_libraries, verify_libraries


class FlashInferArchiveTests(unittest.TestCase):
    def test_only_mapped_modules_are_bound_and_checked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / '90a' / 'cached_ops'
            library = source / 'silu_and_mul' / 'silu_and_mul.so'
            library.parent.mkdir(parents=True)
            library.write_bytes(b'compiled')
            (library.parent / 'other.so').write_bytes(b'unrelated')
            graph_only = source / 'trtllm_mnnvl_comm' / 'trtllm_mnnvl_comm.so'
            graph_only.parent.mkdir()
            graph_only.write_bytes(b'graph')
            def mapping(p):
                return f'1-2 r-xp 0 01:02 {p.stat().st_ino} {p}'
            with patch.object(Path, 'read_text', return_value=mapping(library)+'\n'+mapping(graph_only)):
                self.assertEqual(_mapped(source), {'silu_and_mul':library})
            env = SimpleNamespace(FLASHINFER_JIT_DIR=source)
            modules = {'flashinfer.jit': SimpleNamespace(env=env), 'flashinfer.activation': Mock()}
            with patch.dict('sys.modules', modules), patch('importlib.metadata.version',return_value='0.7.4'), \
                    patch('ember.execution.flashinfer_aot._mapped',return_value={'silu_and_mul':library}) as mapped:
                libs = stage_libraries(root, saving=True)
                self.assertEqual(libs, stage_libraries(root, saving=False))
                verify_libraries(libs)
                mapped.return_value = {}
                with self.assertRaisesRegex(RuntimeError, 'silu_and_mul'):
                    verify_libraries(libs)
                archived = env.FLASHINFER_AOT_DIR / 'silu_and_mul' / library.name
                archived.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    stage_libraries(root, saving=False)
                archived.unlink()
                with self.assertRaisesRegex(ValueError, 'missing'):
                    stage_libraries(root, saving=False)
