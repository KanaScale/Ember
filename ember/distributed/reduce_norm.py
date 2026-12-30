"""Decode reduction + residual RMSNorm, with process-local NVLink bindings."""
import hashlib
from pathlib import Path

import torch
import torch.distributed as dist


class ReduceNorm:
    def __init__(self, group, max_batch, hidden_size, *, enable_pdl=False):
        from flashinfer.comm import create_allreduce_fusion_workspace
        from flashinfer.comm.comm_backend import TorchDistBackend
        from flashinfer.comm import trtllm_mnnvl_ar as backend
        if enable_pdl and torch.cuda.get_device_capability()[0] < 9:
            raise ValueError('MNNVL programmatic dependent launch requires SM90 or newer')
        self.enable_pdl = enable_pdl
        self.group = group
        self.workspace = create_allreduce_fusion_workspace(
            backend='mnnvl', world_size=dist.get_world_size(group), rank=dist.get_rank(group),
            max_token_num=max_batch, hidden_dim=hidden_size, dtype=torch.bfloat16,
            comm_backend=TorchDistBackend(group))
        self.run = backend.trtllm_mnnvl_fused_allreduce_add_rmsnorm
        self.contract = dict(version=1, backend='flashinfer-mnnvl', phase='decode',
            max_batch=max_batch, hidden_size=hidden_size, enable_pdl=enable_pdl,
            source_sha256=hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest(),
            workspace_bytes=self.workspace.workspace_size_bytes,
            state='fresh-peer-bindings-and-reset-lamport',
            output='row-storage', residual='independent-inplace',
            completion_domain='serial-decode-stream')

    def add(self, value, residual, norm, fused=True):
        shape = value.shape
        self.run(value.reshape(-1, shape[-1]), residual.reshape(-1, shape[-1]),
                 norm.weight, self.workspace, epsilon=norm.eps,
                 output=value.reshape(-1, shape[-1]),
                 residual_out=residual.reshape(-1, shape[-1]), launch_with_pdl=self.enable_pdl)
        return value, residual

    def register_resources(self, resources):
        workspace = self.workspace
        resources.contract('decode_reduce_norm', self.contract)
        resources.tensor('tp:reduce_norm_flags', workspace.buffer_flags,
                         owner='tp-collective', content='external')
        resources.handle('tp:reduce_norm_workspace', workspace, owner='tp-collective', pointers={
            'tp:reduce_norm_multicast': workspace.mc_ptr,
            'tp:reduce_norm_peer_table': workspace.uc_ptrs_dev,
            'tp:reduce_norm_local': workspace.uc_ptr_local})

    def reset(self):
        # The pointer table describes fresh peers; never restore its saved contents.
        self.workspace._initialize_protocol()

    def close(self):
        self.workspace.destroy()
