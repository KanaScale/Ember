"""Compile the isolated current function/graph inspector without GPU access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def build(source: Path, directory: Path):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('compile with CUDA_VISIBLE_DEVICES empty')
    if not source.is_file() or directory.exists():
        raise ValueError('source missing or isolated build directory already exists')
    from torch.utils.cpp_extension import load

    directory.mkdir(parents=True, exist_ok=False)
    module = load(
        name='ember_gemm_resource_view', sources=[str(source.resolve())],
        build_directory=str(directory.resolve()), extra_cflags=['-O2'],
        extra_include_paths=['/usr/local/cuda/include'],
        extra_ldflags=['-L/usr/local/cuda/lib64/stubs', '-lcuda'], verbose=True)
    binary = Path(module.__file__)
    receipt = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   binary=str(binary),
                   binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (directory / 'provenance.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    build(args.source, args.directory)
