"""CPU-only provenance gate for the qualified H20 communication experiments.

Run with the SAME Python, cwd and PYTHONPATH as the server. No framework module
is imported. This records selected sources/binaries, not a complete dependency
lock or proof of CUDA compatibility.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


SGLANG_COMMIT = 'b8eab207d843333be3a5a6739678dd59fe47e89a'
COMMUNICATOR = 'srt/distributed/device_communicators/custom_all_reduce_v2.py'
COMMUNICATOR_SHA = '0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6'
FOUNDRY_FILES = {
    'graph.py': '0021353aebc7cacd9aee947085fa2a3a285b364bfe32e943df8b1662300674fb',
    'ops.cpython-312-x86_64-linux-gnu.so': 'adc1f5b44d6def18af6e0f79bebe4f33a4ff1b32dc8dda2b17e0561c1c62f542',
    'integration/sglang/pins.py': '7323a7450867cd12d866c5bbb6dda78202b15f3691a3fc1fc21d57323000cf62',
}
HOOKS_SHA = {
    'push': '292e7b7173abd0a8a93ebc377f7d6330ed3c684a07dd35bec6b21111b49b6d81',
    'tp4-pull': 'bc85ee924d8879406995e38561dcdf47648c03e5c4c951eefaab9bc8d12a9ac3',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def package_root(name):
    spec = importlib.util.find_spec(name)  # top-level lookup: no package execution
    if not spec or not spec.origin or not spec.submodule_search_locations:
        raise ValueError(f'cannot resolve a filesystem package: {name}')
    return Path(spec.origin).resolve().parent


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                   stderr=subprocess.PIPE, timeout=20).strip()


def inspect_sources(sglang, foundry, expected_commit, probe_kind=None, source_manifest=None):
    actual = git(sglang, 'rev-parse', 'HEAD')
    if actual != expected_commit:
        raise ValueError(f'actual SGLang commit {actual} differs from requested {expected_commit}')
    sgl_files = (COMMUNICATOR, 'srt/managers/tp_worker.py',
                 'srt/model_executor/runner_backend/full_cuda_graph_backend.py')
    # A checkout can have instrumentation or file-mode changes: record selected
    # contents explicitly instead of claiming HEAD means every file is pristine.
    selected = {name: sha(sglang / name) for name in sgl_files}
    foundry_names = ['graph.py', 'integration/sglang/hooks.py', 'integration/sglang/pins.py']
    if source_manifest:
        foundry_names += ['integration/sglang/graph_ops.py', 'integration/sglang/archive_check.py', 'libcuda_hook.so']
    foundry_names += [p.name for p in sorted(foundry.glob('ops*.so'))]
    foundry_hashes = {name: sha(foundry / name) for name in foundry_names}
    if probe_kind:
        if actual != SGLANG_COMMIT or selected[COMMUNICATOR] != COMMUNICATOR_SHA:
            raise ValueError('communication probe requires the qualified SGLang source')
        required = {**FOUNDRY_FILES, 'integration/sglang/hooks.py': HOOKS_SHA[probe_kind]}
        if source_manifest:
            candidate = json.loads(Path(source_manifest).read_text())
            if candidate.get('kind') not in ('ember-direct-template-candidate-v1', 'ember-gemm-binding-candidate-v1',
                    'ember-operator-binding-runtime-v1') or probe_kind != 'tp4-pull':
                raise ValueError('source manifest is not a TP4 direct-template candidate')
            required = candidate['foundry_files']
            if set(required) != set(foundry_hashes):
                raise ValueError('candidate source manifest is incomplete')
            expected_hooks = HOOKS_SHA['tp4-pull']
            if candidate['kind'] in ('ember-gemm-binding-candidate-v1','ember-operator-binding-runtime-v1'):
                from experiments.prepare_gemm_binding_model import operator_hooks
                base = candidate['base_foundry_files']
                base_root = Path(candidate['base_overlay'])/'foundry'
                if set(base)!=set(required) or base['integration/sglang/hooks.py']!=expected_hooks:
                    raise ValueError('operator binder has no qualified parent hooks')
                if any(sha(base_root/n)!=h for n,h in base.items()):
                    raise ValueError('operator binder parent provenance changed')
                changes={'integration/sglang/hooks.py'}
                if candidate['kind']=='ember-operator-binding-runtime-v1':
                    runtime=candidate['runtime_provenance']
                    binary='ops.cpython-312-x86_64-linux-gnu.so'
                    if runtime['node_binding_format']!=2 or required[binary]!=runtime['binary_sha256']:
                        raise ValueError('typed node binding runtime provenance mismatch')
                    changes.add(binary)
                if any(required[n]!=h for n,h in base.items() if n not in changes):
                    raise ValueError('operator binder changed an unrelated loader component')
                expected_hooks = hashlib.sha256(operator_hooks(
                    (base_root/'integration/sglang/hooks.py').read_text()).encode()).hexdigest()
            if required['graph.py'] != FOUNDRY_FILES['graph.py'] or required['integration/sglang/hooks.py'] != expected_hooks:
                raise ValueError('candidate changed the qualified Python loader or TP4 hooks')
        mismatches = [name for name, expected in required.items() if foundry_hashes.get(name) != expected]
        if mismatches:
            raise ValueError(f'unqualified Foundry build or wrong probe overlay: {mismatches}')
    return dict(scope='selected source provenance; not complete dependency or GPU validation',
                sglang_root=str(sglang), foundry_root=str(foundry),
                actual_sglang_commit=actual, requested_sglang_commit=expected_commit,
                probe_kind=probe_kind, sglang_files=selected, foundry_files=foundry_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sglang-commit', required=True)
    parser.add_argument('--probe-kind', choices=tuple(HOOKS_SHA))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    result = inspect_sources(package_root('sglang'), package_root('foundry'),
                             args.sglang_commit, args.probe_kind, args.source_manifest)
    result['python'] = sys.executable
    result['package_versions'] = {name: importlib.metadata.version(name)
                                  for name in ('sglang', 'foundry-core', 'torch', 'flashinfer-python')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
