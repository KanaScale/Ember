"""Expand a pinned compressed Foundry archive before the LOAD read boundary.

The caller starts this CPU helper when the service process starts. The optional
Foundry integration gate waits for the ready marker before opening any archive
files; extraction itself overlaps model initialization.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


def stage(package: Path, target: Path, ready: Path, expected_sha256: str,
          *, expected_files: int, expected_bytes: int):
    package, target, ready = map(Path, (package, target, ready))
    if (len(expected_sha256) != 64 or target.exists() or ready.exists()
            or ready.with_suffix('.error').exists()):
        raise ValueError('staging requires a fresh target and pinned package')
    started = time.monotonic()
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError('compressed archive SHA256 differs from pinned package')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=target.name + '.tmp-', dir=target.parent))
    try:
        with subprocess.Popen(('zstd', '-d', '-c', str(package)),
                              stdout=subprocess.PIPE) as decompressor:
            extracted = subprocess.run(('tar', '-xf', '-', '--no-same-owner',
                                        '-C', str(temp)), stdin=decompressor.stdout)
            decompressor.stdout.close()
            if extracted.returncode or decompressor.wait():
                raise RuntimeError('compressed archive extraction failed')
        files = [path for path in temp.rglob('*') if path.is_file()]
        total = sum(path.stat().st_size for path in files)
        if len(files) != expected_files or total != expected_bytes:
            raise ValueError('staged archive inventory differs from pinned SAVE')
        os.replace(temp, target)
        ready.write_text(expected_sha256 + '\n')
        return dict(package_sha256=digest, files=len(files), bytes=total,
                    stage_seconds=time.monotonic() - started)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    package, target, ready, digest, count, size, receipt = sys.argv[1:]
    try:
        result = stage(Path(package), Path(target), Path(ready), digest,
                       expected_files=int(count), expected_bytes=int(size))
    except BaseException as error:
        Path(ready).with_suffix('.error').write_text(f'{type(error).__name__}: {error}\n')
        raise
    Path(receipt).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
