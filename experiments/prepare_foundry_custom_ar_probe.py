"""Patch only the verified rc5 Python integration in an isolated environment."""
import argparse
import hashlib
from pathlib import Path

HASHES = {
    "hooks.py": "d8f54d69b5af05bb285256dade9123c1e619c837839e7673025d10b1546b8710",
    "pins.py": "9ea154b2a212e66eb4b89bc95dadb4c70ccbffd346c3b9a468e70be939168c5e",
}


def prepare(root: Path, apply: bool, restore: bool = False,
            probe_kind: str = 'push') -> None:
    if apply and restore:
        raise ValueError('apply and restore are mutually exclusive')
    changed = {}
    module = {'push': 'foundry_custom_ar_probe',
              'tp4-pull': 'foundry_tp4_pull_probe'}[probe_kind]
    for name, expected in HASHES.items():
        path = root / name
        raw = (path.with_suffix('.py.ember-original') if restore else path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected source: {path}")
        source = raw.decode()
        if name == "pins.py":
            for field in ("disable_custom_all_reduce", "enable_torch_symm_mem"):
                old = f'        "{field}",\n        True,'
                assert source.count(old) == 1
                source = source.replace(old, f'        "{field}",\n        os.environ.get("EMBER_FOUNDRY_CUSTOM_AR_PROBE") != "1",')
        else:
            old = '    _scope = (phase, req_slots, kind)\n    try:\n        with inner:\n            yield'
            new = ('    _scope = (phase, req_slots, kind)\n'
                   f'    from experiments.{module} import probe_scope\n'
                   '    try:\n        with inner, probe_scope(phase, kind):\n            yield')
            assert source.count(old) == 1
            source = source.replace(old, new)
        compile(source, str(path), "exec")
        changed[path] = (raw, source.encode())
    if restore:
        for path, (original, patched) in changed.items():
            if path.read_bytes() != patched:
                raise ValueError(f'patched source has other changes; refusing restore: {path}')
        for path, (original, patched) in changed.items():
            path.write_bytes(original)
            path.with_suffix('.py.ember-original').unlink()
    elif apply:
        for path, source in changed.items():
            backup = path.with_suffix('.py.ember-original')
            if backup.exists():
                raise FileExistsError(backup)
        for path, (original, patched) in changed.items():
            path.with_suffix('.py.ember-original').write_bytes(path.read_bytes())
            path.write_bytes(patched)
    print(f"Verified {len(changed)} rc5 files; applied={apply}, restored={restore}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--integration-dir', type=Path, required=True)
    p.add_argument('--probe-kind', choices=('push', 'tp4-pull'), default='push')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--restore', action='store_true')
    args = p.parse_args()
    prepare(args.integration_dir, args.apply, args.restore, args.probe_kind)
