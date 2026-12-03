"""Create a new isolated Python overlay from the checked lookup build."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


OLD = {
    'libcuda_hook.so': '605f2a0cac65a3c43370e3dc8930f8a8be2a45c03c2ea4e56700a7f57d48270c',
    'ops.cpython-312-x86_64-linux-gnu.so': '8959aa20e1055de41ff1ec9e2a2bfb7d694525054374b50542b65cf98fae5aac',
}
NEW = {
    'libcuda_hook.so': 'cb933e430735b053c80ab6f0ab6e5d866af1d899e9ff78a69a25a87e0cbe99d3',
    'ops.cpython-312-x86_64-linux-gnu.so': '9be6d3a06d5a11ef6e6db8a6fdd7d816527a54f43c3df365e1f48318a88d7fd9',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(root: Path):
    root = root.resolve()
    source, dest = root / 'overlay', root / 'overlay-lookup'
    if dest.exists():
        raise ValueError('refuse to overwrite lookup overlay')
    built = root / 'build/lib.linux-x86_64-cpython-312/foundry'
    for name, expected in OLD.items():
        if sha(source / 'foundry' / name) != expected:
            raise ValueError(f'old isolated overlay changed: {name}')
    for name, expected in NEW.items():
        if sha(built / name) != expected:
            raise ValueError(f'checked lookup build changed: {name}')

    def ignore(directory, names):
        return {name for name in names if name in OLD or name.endswith('.before-lookup.so')}

    shutil.copytree(source, dest, ignore=ignore)
    for name in NEW:
        shutil.copy2(built / name, dest / 'foundry' / name)
    manifest = {'source': str(source), 'dest': str(dest), 'binaries': NEW}
    (dest / 'candidate-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('isolated_root', type=Path)
    args = parser.parse_args()
    print(stage(args.isolated_root))
