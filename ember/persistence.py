"""Foundry process bootstrap shared by serving and experiment entry points."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path


def ensure_foundry_hook(mode: str, module: str) -> None:
    """Re-exec before CUDA initialization so driver calls reach Foundry's hook."""
    if mode not in ("save", "load"):
        return
    if os.environ.get("EMBER_FOUNDRY_REEXEC") == "1":
        return
    spec = importlib.util.find_spec("foundry.ops")
    if spec is None or spec.origin is None:
        raise RuntimeError("install foundry-core for SAVE/LOAD mode")
    hook = Path(spec.origin).parent / "libcuda_hook.so"
    if not hook.is_file():
        raise RuntimeError(f"Foundry CUDA hook not found: {hook}")
    env = os.environ.copy()
    preload = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = f"{hook}:{preload}" if preload else str(hook)
    env["FOUNDRY_MODE"] = mode
    env["EMBER_FOUNDRY_REEXEC"] = "1"
    os.execve(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]], env)


def prepare_foundry(mode: str, archive: str | None, base_addr: int, region_size: str) -> dict[str, float]:
    """Prepare Foundry and return stage timings from the post-hook process."""
    if mode not in ("save", "load"):
        return {}
    import foundry
    import torch

    started = time.perf_counter()
    stages: dict[str, float] = {}
    if mode == "load":
        assert archive is not None
        foundry.ops.set_skip_fatbin_processing(True)
        stage_started = time.perf_counter()
        foundry.ops.load_cuda_modules_and_libraries(archive)
        stages["kernel_binary_load"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    torch.cuda.init()
    stages["cuda_init"] = time.perf_counter() - stage_started
    # Older Foundry bindings return None on success; newer ones return bool.
    stage_started = time.perf_counter()
    if foundry.ops.set_allocation_region(base_addr, foundry.parse_size(region_size)) is False:
        raise RuntimeError("Foundry could not reserve the requested GPU address region")
    stages["allocation_region"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    torch._C._cuda_getCurrentBlasHandle()
    stages["cublas_handle"] = time.perf_counter() - stage_started
    stages["total_foundry_prepare"] = time.perf_counter() - started
    return stages
