"""Foundry process bootstrap shared by serving and experiment entry points."""

from __future__ import annotations

import importlib.util
import importlib.metadata
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def foundry_runtime_identity(package_dir: Path | None = None) -> dict:
    """Fingerprint the graph API, extension and hook without importing CUDA.

    Package versions alone cannot distinguish local builds of the same rc5.
    This is a selected-runtime identity, not a complete environment lock.
    """
    if package_dir is None:
        spec = importlib.util.find_spec('foundry')
        if spec is None or spec.origin is None:
            raise RuntimeError('install foundry-core for SAVE/LOAD mode')
        package_dir = Path(spec.origin).resolve().parent
    extensions = sorted(package_dir.glob('ops*.so'))
    if (package_dir / 'libfoundry_ops.so').is_file():
        extensions.append(package_dir / 'libfoundry_ops.so')
    if len(extensions) != 1:
        raise RuntimeError('expected one Foundry native extension for this Linux runtime')
    # Old rc5 exposes ops as a CPython extension; current rc5 uses ops.py,
    # _loader.py and libfoundry_ops.so. Include root-level Python implementations
    # so an unchanged native binary cannot hide a changed loader/allocator.
    for required in ('__init__.py', 'graph.py'):
        if not (package_dir / required).is_file():
            raise RuntimeError(f'missing Foundry runtime file: {required}')
    paths = [*sorted(package_dir.glob('*.py')), package_dir / 'libcuda_hook.so', *extensions]
    hashes = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    return {'schema_version': 1, 'foundry_version': importlib.metadata.version('foundry-core'),
            'files': hashes}


def validate_ember_archive_runtime(archive: Path, *, required: bool = True, digest=None) -> dict | None:
    """Reject an incompatible Ember archive before importing its CUDA binaries.

    Non-Ember experiment archives may omit ember.json. Legacy Ember archives
    have no trustworthy build identity and require a fresh SAVE (or the original
    code/environment); never backfill today's fingerprint onto old captured code.
    """
    path = archive / 'ember.json'
    if not required and not path.exists():
        return None
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('execution image rank archive checksum mismatch')
    record = json.loads(raw)
    if record.get('format_version') != 2 or not isinstance(record.get('runtime_identity'), dict):
        raise ValueError('Ember archive lacks a verified runtime identity; create a new SAVE '
                         'directory with this runtime, or use the original code/environment')
    if record['runtime_identity'] != foundry_runtime_identity():
        raise ValueError('Foundry build differs from the Ember SAVE runtime; use the matching '
                         'build or create a new SAVE directory')
    return record


class RankArchive:
    """One verified snapshot per worker startup; never shared across LOADs."""
    def __init__(self, path):
        self.path = Path(path)
        self.record = None

    def _stamp(self):
        stat = (self.path / 'ember.json').stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def verify(self, *, digest=None):
        if self.record is not None:
            if self.stamp != self._stamp():
                raise ValueError('rank archive changed during LOAD')
            return
        self.stamp = self._stamp()
        self.record = (validate_ember_archive_runtime(self.path, digest=digest) if digest is not None
                       else validate_ember_archive_runtime(self.path))
        self.verified_at = time.perf_counter()

    def consume(self, path):
        if Path(path) != self.path or self.record is None or self.stamp != self._stamp():
            raise ValueError('rank archive changed during LOAD')
        record, self.record = self.record, None
        return record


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


def prepare_foundry(mode: str, archive: str | None, base_addr: int, region_size: str,
                    *, require_ember_archive: bool = True, snapshot=None, graph_kind='decode') -> dict[str, float]:
    """Prepare Foundry and return stage timings from the post-hook process."""
    if mode not in ("save", "load"):
        return {}
    identity_started = time.perf_counter()
    if mode == 'load':
        assert archive is not None
        if snapshot is not None:
            if snapshot.path != Path(archive):
                raise ValueError('wrong rank archive')
            snapshot.verify()
        else:
            validate_ember_archive_runtime(Path(archive), required=require_ember_archive)
    identity_seconds = time.perf_counter() - identity_started
    import foundry
    import torch

    started = identity_started
    stages: dict[str, float] = {}
    if mode == "load":
        stages['archive_runtime_check'] = identity_seconds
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
    if mode == "load":
        # Driver-only graph copies: no replay, torch allocation or VMM cursor
        # movement. Hide exec-pool growth behind weight/resource preparation.
        paths = sorted(Path(archive).glob(f"graph_*_{graph_kind}_*.json"),
                       key=lambda path: int(path.name.split("_")[1]))
        stage_started = time.perf_counter()
        foundry.CUDAGraph.start_exec_pool_prewarm([str(path) for path in paths])
        stages["exec_pool_prewarm_submit"] = time.perf_counter() - stage_started
    stages["total_foundry_prepare"] = time.perf_counter() - started
    return stages
