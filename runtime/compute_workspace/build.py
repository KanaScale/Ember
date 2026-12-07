"""Offline build for the installed Torch ABI; never compile during LOAD."""
import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from torch.utils.cpp_extension import load
    print(load(name='ember_blas_workspace',sources=[str(Path(__file__).with_name('blas.cpp'))],
        build_directory=str(args.output.resolve()),extra_include_paths=['/usr/local/cuda/include'],
        extra_cflags=['-O2'],extra_ldflags=['-ltorch_cuda','-lc10_cuda'],
        with_cuda=False,is_python_module=False,verbose=True))

if __name__=='__main__':main()
