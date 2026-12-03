"""CPU compilation of the borrowed matrix-view adapter; no CUDA context needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def build(directory):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('compile with CUDA_VISIBLE_DEVICES empty')
    from torch.utils.cpp_extension import load
    directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('gemm_resource_view.cpp')
    module=load(name='ember_gemm_resource_view',sources=[str(source)],build_directory=str(directory),
                extra_cflags=['-O2'],extra_include_paths=['/usr/local/cuda/include'],
                extra_ldflags=['-L/usr/local/cuda/lib64/stubs','-lcuda'],verbose=True)
    binary=Path(module.__file__)
    (directory/'provenance.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest()),indent=2)+'\n')
    print(str(binary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    build(a.directory.resolve())
