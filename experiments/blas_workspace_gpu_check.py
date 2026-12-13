"""Preserve Torch GEMM outputs while overwriting borrowed scratch between calls."""
import json
import os
from pathlib import Path
import torch
from ember.resources.blas_workspace import BlasWorkspace,BLAS_BYTES

torch.cuda.set_device(0)
torch.ops.load_library(os.environ['EMBER_BLAS_AUDIT_LIBRARY'])
stream=torch.cuda.Stream()
workspace=torch.empty(128*1024*1024,dtype=torch.uint8,device='cuda')
torch.manual_seed(841)
matrices=[(torch.randn((rows,256),device='cuda',dtype=torch.bfloat16),
           torch.randn((256,512),device='cuda',dtype=torch.bfloat16)) for rows in (1,64,192)]
expected=[(a@b).clone() for a,b in matrices]
stream.wait_stream(torch.cuda.current_stream())
binding=BlasWorkspace(workspace[:BLAS_BYTES],stream)
with torch.cuda.stream(stream):
    for (a,b),reference in zip(matrices,expected):
        workspace.fill_(0xA5)
        actual=a@b
        stream.synchronize()
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
rows=[row for row in torch.ops.ember_blas_audit.snapshot() if row[2]==stream.cuda_stream]
assert len(rows)==1 and rows[0][3]==workspace.data_ptr() and rows[0][4]==BLAS_BYTES
binding.close()
assert not [r for r in torch.ops.ember_blas_audit.snapshot() if r[2]==stream.cuda_stream]
binding=BlasWorkspace(workspace[:BLAS_BYTES],stream)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph,stream=stream):
    output=matrices[-1][0]@matrices[-1][1]
graph.replay();torch.cuda.synchronize()
torch.testing.assert_close(output,expected[-1],rtol=0,atol=0)
graph.reset()
assert not [r for r in torch.ops.ember_blas_audit.snapshot() if r[2]==stream.cuda_stream]
binding.close()
Path(os.environ['EMBER_BLAS_GPU_CHECK_RESULT']).write_text(json.dumps({'passed':True,'workspace_bytes':BLAS_BYTES,'shapes':[1,64,192],'pointer_stable':True,'unbind_removed_cache':True,'graph_reset_before_unbind':True},indent=2))
