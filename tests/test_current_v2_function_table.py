"""Bounded CPU test for all-node current function resolution."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests import test_current_v2_sections as fixture_module


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / 'experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source'
ORACLE = ROOT / 'experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph'


class CurrentV2FunctionTableTest(unittest.TestCase):
    def test_cpu_fake_cannot_cross_native_handle_boundary(self):
        fixture = fixture_module.CurrentV2SectionsTest(
            'test_eleven_sections_round_trip_without_archive_inputs')
        fixture.setUp()
        try:
            sections = fixture.plan.produce()
            with self.assertRaisesRegex(ValueError, 'not a native handle'):
                sections.native_payload()
        finally:
            fixture.tearDown()

    def test_full_graph_resolves_and_failures_are_recoverable(self):
        if not shutil.which('g++'):
            self.skipTest('C++ compiler unavailable')
        with tempfile.TemporaryDirectory() as temp:
            executable = Path(temp) / 'current_v2_functions.exe'
            subprocess.run([
                'g++', '-std=c++17', '-O2', '-Wall', '-Wextra',
                '-I' + str(HEADER), '-I' + str(ROOT / 'experiments'),
                str(ROOT / 'experiments/current_v2_native_host_preflight.cpp'),
                str(ROOT / 'experiments/current_v2_function_table.cpp'),
                str(ROOT / 'tests/current_v2_function_table_main.cpp'),
                '-o', str(executable),
            ], check=True, capture_output=True, text=True)
            result = subprocess.run([str(executable), str(ORACLE)],
                                    check=True, capture_output=True, text=True)
            self.assertIn('graph_nodes=1095 kernels=1094', result.stdout)
            self.assertIn('missing_last=rejected', result.stdout)


if __name__ == '__main__':
    unittest.main()
