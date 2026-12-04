"""Build an isolated FlashInfer module with a shared execution/description path."""
from pathlib import Path
import argparse,hashlib,json,time

def build(output):
    import flashinfer.jit.env as env
    from flashinfer.jit.core import gen_jit_spec
    output.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent
    header=Path(env.FLASHINFER_INCLUDE_DIR)/'flashinfer/norm.cuh'
    source=Path(env.FLASHINFER_CSRC_DIR)/'norm.cu'
    expected={header:'31156798c949ae551b3149ce22c4edf80013b324a7ac695340dd378ea9903704',
              source:'33a537f1d2762f71702e9e02d2c289225b3339e103641295679c3163432d869e'}
    for path,digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'FlashInfer source requires qualification: {path}')
    original=header.read_text()
    made=original.replace('#include <numeric>','#include <numeric>\n#include <vector>')
    made=made.replace('namespace norm {','namespace norm {\n'+(here/'descriptor.inc').read_text(),1)
    for name in ('RMSNorm','FusedAddRMSNorm'):
        start=made.index('cudaError_t '+name+'(')
        end=made.index('\n}',start)+2
        part=made[start:end]
        assert part.count('cudaStream_t stream = 0)')==1
        part=part.replace('cudaStream_t stream = 0)',
            'cudaStream_t stream = 0, EmberNormDescriptor* descriptor = nullptr)')
        needle='FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, kernel,'
        assert part.count(needle)==1
        pos=part.index(needle);tail=part.index('));',pos)+3
        launch=part[pos:tail]
        emit=launch.replace('cudaLaunchKernelEx(&config, kernel,','EmberDescribeNorm(descriptor, config, kernel,')
        part=part[:pos]+'if (descriptor) { '+emit+' } else { '+launch+' }'+part[tail:]
        made=made[:start]+part+made[end:]
    local_header=output/'norm.cuh';local_header.write_text(made)
    # Absolute include avoids relying on include-directory ordering; the rest of
    # the unchanged header resolves against the qualified installed include tree.
    patched=source.read_text().replace('#include <flashinfer/norm.cuh>',f'#include "{local_header}"')
    patched+='\n'+(here/'export.inc').read_text()
    local_source=output/'norm.cu';local_source.write_text(patched)
    started=time.monotonic()
    spec=gen_jit_spec('ember_norm_descriptors_v2',
        [local_source,Path(env.FLASHINFER_CSRC_DIR)/'flashinfer_norm_binding.cu'],
        extra_cuda_cflags=['-DENABLE_BF16','-DENABLE_FP8'],
        extra_include_paths=[Path(env.FLASHINFER_INCLUDE_DIR)/'flashinfer'])
    module=spec.build_and_load()
    paths={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
           (header,source,local_header,local_source,here/'descriptor.inc',here/'export.inc')}
    result=dict(build_seconds=time.monotonic()-started,sources=paths,
                module_path=str(spec.jit_library_path))
    (output/'build.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output)
