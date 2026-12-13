"""Build a private H20 FlashInfer 0.7.4 SM90 prefill module, without changing its JIT cache."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

URI='batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False_sm90'
HEADERS={'epilogue.cuh':'196a68505ad49389c139a768f3eb551addb1d9414b67d80c8a0e38b62c0c3c3f',
         'prefill_sm90.cuh':'0b20b38b91b295202258203cc484d588fc6251b6eacea9da4c0d5f57ea104ad9'}


def build(out):
    original=(Path.home()/'.cache/flashinfer/0.7.4/90a/cached_ops'/URI).resolve()
    ninja=(original/'build.ninja').read_text()
    root=Path(re.search(r'-isystem (\S+/flashinfer/data/include) ',ninja)[1])
    headers=Path('flashinfer/attention/hopper')
    inc=root/headers
    generated=out/'include'/headers
    dest=out/'aot'/URI
    src={k:(inc/k).read_text() for k in HEADERS}
    assert all(sha256(src[k].encode()).hexdigest()==v for k,v in HEADERS.items())
    # sync is itself an arrival. A separate arrive with the same participants
    # and ID can satisfy the count before every warp has stored its rows.
    early="""    cutlass::arch::NamedBarrier::arrive(NUM_MMA_THREADS,
                                        cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);"""
    assert src['epilogue.cuh'].count(early)==1
    src['epilogue.cuh']=src['epilogue.cuh'].replace(early,'')
    anchor='qo_head_idx, qo_indptr, qo_len, write_warp_idx);'
    assert src['epilogue.cuh'].count(anchor)==1
    src['epilogue.cuh']=src['epilogue.cuh'].replace(anchor,anchor+"""
    // smem_o aliases smem_v. Do not let the last warp admit the next V
    // while another MMA warp still reads the preceding output tile.
    cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS,
                                      cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);""")
    generated.mkdir(parents=True)
    dest.mkdir(parents=True)
    for name,body in src.items():
        def include(match):
            path=match[1]
            if path in HEADERS or not (inc/path).is_file():
                return match[0]
            return '#include "'+str((inc/path).resolve())+'"'
        (generated/name).write_text(re.sub(r'#include "([^"]+)"',include,body))
    assert str(original) in ninja and 'common_cflags = ' in ninja
    spec=ninja.replace(str(original),str(dest)).replace('common_cflags = ','common_cflags = -I'+str(out/'include')+' ')
    assert all(line.startswith('build '+str(dest)+'/') for line in spec.splitlines() if line.startswith('build '))
    (dest/'build.ninja').write_text(spec)
    with (out/'build.log').open('w') as f:
        subprocess.run(['ninja','-j4'],cwd=dest,stdout=f,stderr=subprocess.STDOUT,check=True)
    deps=subprocess.check_output(['ninja','-t','deps'],cwd=dest,text=True)
    assert str(generated/'epilogue.cuh') in deps
    def digest(p):return sha256(p.read_bytes()).hexdigest()
    lib=URI+'.so'
    record=dict(original=digest(original/lib),patched=digest(dest/lib),headers=HEADERS,stock=str(original/lib),
                ninja=digest(original/'build.ninja'),builder=digest(Path(__file__)),library=str(dest/lib))
    (out/'identity.json').write_text(json.dumps(record,indent=2))
    print(record)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
