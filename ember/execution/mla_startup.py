"""Static launch ABI for MiniCPM3 eager prefill after Foundry decode restore."""
from hashlib import sha256
import json
from pathlib import Path

import torch

from .image_startup import Operators, _writer, _compile_selection


def _signature(model,cache,group):
    root = Path(__file__).resolve().parents[1]
    sources = {f:sha256((root/f).read_bytes()).hexdigest()
               for f in ('models/mla_prepare.py','execution/greedy_kernels.py')}
    return dict(version=1,layout=cache.layout.contract(),sources=sources,
                torch=str(torch.__version__),cuda=torch.version.cuda,
                capability=list(torch.cuda.get_device_capability()),
                rank=group.rank,world=group.world_size,width=model.lm_head.out_features,
                vocab=model.config.vocab_size)


class MLAOperators(Operators):
    names = {'mla','candidate','select'}

    def bind(self,model,cache,group):
        if self.plan['signature']!=_signature(model,cache,group):
            raise ValueError('incompatible MLA startup bundle')
        self._load()
        model.model.mla_kernel = self.prepare
        model.lm_head.selection = self

    def prepare(self,q,k,c,angles,slots,cache,layer):
        rows,heads = q.shape[:2]
        y = q.new_empty((rows,heads,cache.layout.stored_rope))
        self._run('mla',rows,heads+1,'OOOOOOOOOOO',
                  (q,k,c,*angles,slots,y,cache.rope[layer],cache.latent[layer],None,None))
        return y


def archive_or_bind(path,model,cache,group,*,saving):
    manifest = path/'mla_startup.json'
    ops = None
    if saving:
        from ember.models.mla_prepare import _prepare
        kernels = {}
        emit = _writer(path,kernels)
        p = cache.layout
        bf,fp = torch.bfloat16,torch.float32
        stride = p.nope_dim+p.rope_dim
        emit('mla',_prepare.warmup(bf,bf,bf,fp,fp,torch.int64,bf,bf,bf,
             p.heads,p.rope_dim,p.stored_rope,p.rank,p.heads*stride,stride,p.rank+p.rope_dim,p.rank,
             num_warps=1,enable_fp_fusion=False,grid=(1,p.heads+1)),9)
        _compile_selection(emit,model.config,model.lm_head.out_features,group)
        manifest.write_text(json.dumps(dict(signature=_signature(model,cache,group),kernels=kernels)))
    else:
        ops = MLAOperators(path,json.loads(manifest.read_bytes()))
        try:
            ops.bind(model,cache,group)
        except BaseException:
            ops.close()
            raise
    return ops,sha256(manifest.read_bytes()).hexdigest()
