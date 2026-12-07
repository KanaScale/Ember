"""Bind the installed norm backend once, before model execution and graph work."""
import hashlib
from pathlib import Path
import torch


class PreparedNorm:
    def __init__(self, device):
        import flashinfer.norm as norm
        from flashinfer.utils import device_support_pdl
        device = torch.device(device)
        pdl = device_support_pdl(device)
        use_cuda = norm._use_cuda_norm(device)
        self.contract = {'version':1, 'backend':'cuda-jit' if use_cuda else 'cute-dsl',
            'enable_pdl':pdl, 'device_capability':list(torch.cuda.get_device_capability(device)),
            'norm_source_sha256':hashlib.sha256(Path(norm.__file__).read_bytes()).hexdigest(),
            'selection_lifetime':'worker', 'input_layout':'2d', 'weight_bias':0.0}
        if use_cuda:
            kernel = norm.get_norm_module()
            self.run = lambda out,x,w,eps: kernel.rmsnorm(out,x,w,eps,pdl)
            self.add = lambda x,r,w,eps: kernel.fused_add_rmsnorm(x,r,w,eps,pdl)
        else:
            self.run = lambda out,x,w,eps: norm.rmsnorm_cute(x,w,out,eps,weight_bias=0.0,enable_pdl=pdl)
            self.add = lambda x,r,w,eps: norm.fused_add_rmsnorm_cute(x,r,w,eps,weight_bias=0.0,enable_pdl=pdl)

    def rmsnorm(self,x,weight,eps):
        out = torch.empty_like(x)
        self.run(out,x,weight,eps)
        return out
