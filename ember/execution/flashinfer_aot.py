"""Persist only FlashInfer operators used outside the restored graphs."""
from hashlib import sha256
import json
from pathlib import Path


def _mapped(root, *, operator='silu_and_mul'):
    # Only the standard FlashInfer <module>/<module>.so layout qualifies.
    result = {}
    for row in Path('/proc/self/maps').read_text().splitlines():
        if str(root) not in row:
            continue
        _, _, _, _, inode, name = row.split(maxsplit=5)
        path = Path(name)
        # MNNVL, for example, runs during SAVE but replays inside decode graphs.
        if path.stem != operator and not path.stem.startswith('batch_prefill_with_kv_cache_'):
            continue
        if path.parent.parent == root and path.name == path.parent.name + '.so':
            if path.stat().st_ino != int(inode):
                raise RuntimeError('FlashInfer library changed during SAVE')
            result[path.stem] = path
    return result


def _inventory(root):
    result = {}
    for path in sorted(root.glob('*/*.so')):
        if path.stem != path.parent.name:
            raise ValueError('unexpected FlashInfer library layout')
        result[path.stem] = sha256(path.read_bytes()).hexdigest()
    return result


def stage_libraries(archive, *, saving, operator='silu_and_mul'):
    from flashinfer.jit import env
    from importlib.metadata import version
    root = (archive / 'flashinfer-aot').resolve()
    manifest = root / 'libraries.json'
    if saving:
        from shutil import copyfile
        for name, source in _mapped(env.FLASHINFER_JIT_DIR.resolve(), operator=operator).items():
            (root / name).mkdir(parents=True)
            copyfile(source, root / name / source.name)
    record = dict(version=version('flashinfer-python'), target=env.FLASHINFER_JIT_DIR.parent.name,
                  libraries=_inventory(root))
    if operator not in record['libraries']:
        raise ValueError(f'missing prefill operator {operator} in FlashInfer archive')
    if saving:
        manifest.write_text(json.dumps(record))
    else:
        if json.loads(manifest.read_text()) != record:
            raise ValueError('incompatible FlashInfer libraries; create a new SAVE')
        env.FLASHINFER_AOT_DIR = root
    return record['libraries']


def verify_libraries(libraries, *, operator='silu_and_mul'):
    from flashinfer.jit import env
    if operator == 'silu_and_mul':
        from flashinfer.activation import get_act_and_mul_module
        get_act_and_mul_module('silu')
    missing = libraries.keys() - _mapped(env.FLASHINFER_AOT_DIR, operator=operator).keys()
    if missing:
        raise RuntimeError(f'FlashInfer failed to bind archived modules: {sorted(missing)}')
