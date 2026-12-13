"""Foundry bootstrap compatibility checks without touching CUDA."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ember.graphs.persistence import prepare_foundry


class FoundryBootstrapTests(unittest.TestCase):
    def _run_with_result(self, mode: str, region_result: object) -> tuple[list[str], dict]:
        calls: list[str] = []

        def record(name: str, result: object = None):
            calls.append(name)
            return result

        foundry = SimpleNamespace(
            CUDAGraph=SimpleNamespace(start_exec_pool_prewarm=lambda paths: record("exec_prewarm")),
            parse_size=lambda size: record(f"parse:{size}", 123),
            ops=SimpleNamespace(
                set_skip_fatbin_processing=lambda enabled: record(f"skip:{enabled}"),
                load_cuda_modules_and_libraries=lambda path: record(f"load:{path}"),
                set_allocation_region=lambda addr, size: record(
                    f"region:{addr}:{size}", region_result,
                ),
            ),
        )
        torch = SimpleNamespace(
            cuda=SimpleNamespace(init=lambda: record("cuda_init")),
            _C=SimpleNamespace(_cuda_getCurrentBlasHandle=lambda: record("blas")),
        )
        with patch.dict(sys.modules, {"foundry": foundry, "torch": torch}):
            stages = prepare_foundry(mode, "/tmp/archive", 4096, "16GB",
                                     require_ember_archive=False)
        return calls, stages

    def test_legacy_none_return_succeeds_after_cuda_init(self):
        calls, stages = self._run_with_result("save", None)
        self.assertEqual(calls, [
            "cuda_init", "parse:16GB", "region:4096:123", "blas",
        ])
        self.assertEqual(set(stages), {
            "cuda_init", "allocation_region", "cublas_handle", "total_foundry_prepare",
        })
        self.assertTrue(all(value >= 0 for value in stages.values()))

    def test_load_imports_binaries_before_cuda_init(self):
        calls, stages = self._run_with_result("load", True)
        self.assertEqual(calls, [
            "skip:True", "load:/tmp/archive", "cuda_init",
            "parse:16GB", "region:4096:123", "blas", "exec_prewarm",
        ])
        self.assertIn("kernel_binary_load", stages)

    def test_non_foundry_mode_has_no_bootstrap_stages(self):
        self.assertEqual(prepare_foundry("native", None, 4096, "16GB"), {})

    def test_explicit_false_region_result_fails(self):
        calls: list[str] = []
        foundry = SimpleNamespace(
            parse_size=lambda _: 123,
            ops=SimpleNamespace(set_allocation_region=lambda _addr, _size: False),
        )
        torch = SimpleNamespace(
            cuda=SimpleNamespace(init=lambda: calls.append("cuda_init")),
            _C=SimpleNamespace(_cuda_getCurrentBlasHandle=lambda: calls.append("blas")),
        )
        with patch.dict(sys.modules, {"foundry": foundry, "torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "reserve"):
                prepare_foundry("save", "/tmp/archive", 4096, "16GB")
        self.assertEqual(calls, ["cuda_init"])


if __name__ == "__main__":
    unittest.main()
