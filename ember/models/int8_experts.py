"""Sparse W8A16. Only selected local experts read weights; no unpacked bank."""
import torch
from torch import nn
from torch.nn import functional as F
from .expert_parallel import ExpertParallelMLP


class Int8Experts(ExpertParallelMLP):
    def __init__(self, config, collective, **kwargs):
        if kwargs.get('fused_moe'):
            raise ValueError('INT8 expert layout cannot use the BF16 interleaved kernel')
        super().__init__(config, collective, **kwargs)
        self.logical_partitions = getattr(kwargs.get('expert_options'),'logical_partitions',0)
        e = self.experts
        for name in ('gate_up_proj','down_proj'):
            original = getattr(e,name)
            shape = original.shape
            setattr(e,name,nn.Parameter(torch.empty(shape,device=original.device,dtype=torch.uint8),False))
            e.register_parameter(name+'_scale',nn.Parameter(torch.empty(*shape[:-1],1,device=original.device),False))

    def forward(self, x, *, tactic=None, local_prefill=False):
        tokens = x.reshape(-1,x.size(-1))
        if local_prefill:
            tokens = self.collective.gather_expert_input(tokens)
        scores, ids = F.softmax(self.gate(tokens).float(),dim=-1).topk(self.top_k,dim=-1)
        if self.norm_topk_prob:
            scores = scores/scores.sum(-1,keepdim=True)
        if tokens.is_cuda:
            from .int8_expert_kernel import routed
            dest = None
            if self.logical_partitions:
                dest = self.collective.route_buffer(ids.shape,tokens.size(-1))
            out = routed(tokens,ids,scores,self.experts,self.expert_start,
                         unreduced=bool(self.logical_partitions),destination=dest)
            if out.ndim==3:
                # Each top-k position has exactly one contributing rank. Rebuild
                # the original reduction tree before rounding each partial.
                routes = (self.collective.reduce_expert_groups(out,staged=True) if dest is not None
                          else self.collective.reduce_expert_groups(out))
                width = self.logical_partitions or self.collective.world_size
                return ordered_sum(routes,ids,self.num_experts//width,width,x.dtype).reshape_as(x)
        else:
            out = reference(tokens,ids,scores,self.experts,self.expert_start)
        reduce = self.collective.scatter_prefill if local_prefill else self.collective.all_reduce
        return reduce(out).reshape_as(x)


def ordered_sum(routes,ids,count,width,dtype):
    owners = ids//count
    parts = [torch.where((owners==r).unsqueeze(-1),routes,0.).sum(1).to(dtype)
             for r in range(width)]
    return parts[0]+parts[1] if width==2 else torch.stack(parts).sum(0)


def reference(x, ids, scores, bank, start):
    def linear(v, name, i):
        weight = getattr(bank,name)[i].float()-128
        return F.linear(v.float(),weight)*getattr(bank,name+'_scale')[i,:,0].float()
    out = torch.zeros_like(x,dtype=torch.float32)
    for row in range(len(x)):
        for index,prob in zip(ids[row].tolist(),scores[row]):
            if hasattr(bank,'placement'):
                index = int(bank.placement[index])
            local = index-start
            if 0 <= local < len(bank.down_proj):
                g,u = linear(x[row],'gate_up_proj',local).chunk(2)
                a = (F.silu(g)*u).to(x.dtype)
                out[row] += linear(a,'down_proj',local)*prob
    return out.to(x.dtype)
