"""Bind the existing GEMM backend to schema-owned scratch before graph creation."""
import hashlib
import os
from pathlib import Path

from .resource_schema import ResourceSpec, ResourceUse, OperationSpec
from .resource_manifest import StorageSpec
from .resource_plan import compile_plan

BLAS_BYTES=32*1024*1024
CAPABILITY='blas-attention-serial-scratch-v1'


def compute_workspace_plan(attention_plan, *, isolation=''):
    from dataclasses import replace
    separate = isolation == 'attention'
    slots = len(attention_plan.resources) if separate else 1
    if len(attention_plan.slots)!=slots or any(s.nbytes!=128*1024*1024 for s in attention_plan.slots):
        raise ValueError('shared BLAS workspace requires qualified 128 MiB attention slots')
    # Keep BLAS bound to the first decode slot even when the other buckets are private.
    resources=[replace(r,owner=r.id if separate and i else 'compute-workspace',capability=CAPABILITY)
               for i,r in enumerate(attention_plan.resources)]
    operations=[replace(o,serial_domain='worker-compute') for o in attention_plan.operations]
    owner = 'blas-workspace' if isolation == 'blas' else 'compute-workspace'
    resources.append(ResourceSpec('blas.float',owner,
        StorageSpec('blas.float',BLAS_BYTES,'uint8',alignment=256,initialization='zero'),
        scope='rank',reuse='scratch',capability=CAPABILITY))
    operations.append(OperationSpec('blas.execute',(ResourceUse('blas.float','scratch'),),
                                    serial_domain='worker-compute'))
    return compile_plan(resources,operations,share_scratch=True,capabilities=(CAPABILITY,))


class BlasWorkspace:
    def __init__(self, tensor, stream):
        import torch
        path=Path(os.environ.get('EMBER_BLAS_WORKSPACE_LIBRARY',
            str(Path(__file__).resolve().parents[2]/'runtime/compute_workspace/build/ember_blas_workspace.so')))
        self.contract={'version':1,'resource':'blas.float','bytes':BLAS_BYTES,
            'completion_domain':'worker-compute','backend':'existing-torch-cublas',
            'torch':torch.__version__,'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        torch.ops.load_library(str(path))
        self.tensor,self.stream=tensor,stream.cuda_stream
        with torch.cuda.stream(stream):
            self.handle=torch.ops.ember_compute_workspace.bind(tensor)

    def register_resources(self,resources):
        resources.contract('blas_workspace',self.contract)
        resources.handle('blas:binding',self,owner='compute-workspace',
                         pointers={'workspace':self.tensor.data_ptr()})

    def close(self):
        import torch
        torch.ops.ember_compute_workspace.unbind(self.handle,self.stream,self.tensor.data_ptr())
        self.tensor=None
