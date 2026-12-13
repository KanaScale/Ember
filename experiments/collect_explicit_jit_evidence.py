"""Package the bounded explicit-JIT experiment receipts and tested sources."""
from pathlib import Path
import hashlib
import json
import tarfile

root = Path('/home/kanascale/Ember/experiments/runs/explicit-jit-abi-20261203')
target = root / 'results/explicit-jit-abi-verified-evidence.tar.gz'
if target.exists():
    raise ValueError('evidence archive already exists')
selected = set()
for path in (root / 'results').glob('qknorm-*'):
    if path.is_file():
        selected.add(path)
    elif path.is_dir():
        selected.update(p for p in path.rglob('*') if p.is_file())
for relative in (
    'experiments/graph63_current_operator_lowering.py',
    'experiments/run_all64_sharedpath_performance.py',
    'experiments/run_explicit_jit_abi.py',
    'experiments/run_explicit_jit_load_comparison.py',
    'experiments/run_explicit_jit_validation.py',
    'experiments/overlays/explicit-jit-abi/launch_sink.inc',
    'experiments/overlays/explicit-jit-abi/qknorm_describe.inc',
    'experiments/overlays/explicit-jit-abi/apply.py',
    'experiments/overlays/explicit-jit-abi/smoke_qknorm.py',
    'ember/bindings/launch_descriptor.py',
    'sglang-snapshot/python/sglang/kernels/jit/include/sgl_kernel/utils.cuh',
    'sglang-snapshot/python/sglang/kernels/jit/csrc/elementwise/qknorm.cuh',
    'sglang-snapshot/python/sglang/kernels/ops/layernorm/norm.py',
):
    selected.add(root / relative)
if not all(p.is_file() for p in selected):
    raise ValueError('evidence source missing')
manifest = {str(p.relative_to(root)): dict(size=p.stat().st_size,
    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(selected)}
manifest_path = root / 'results/explicit-jit-abi-verified-evidence-manifest.json'
manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
with tarfile.open(target, 'w:gz') as archive:
    for path in sorted(selected | {manifest_path}):
        archive.add(path, arcname=str(path.relative_to(root)))
print(json.dumps(dict(files=len(manifest), archive=str(target),
    archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
