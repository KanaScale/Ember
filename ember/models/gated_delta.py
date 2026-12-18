"""Rank-local Gated DeltaNet. Input is one unpadded request in token order."""
import torch
import torch.nn.functional as F


class GatedDelta:
    def __init__(self, plan, weights, eps):
        self.plan, self.eps = plan, eps
        self.qkv = weights['in_proj_qkv.weight']
        self.conv = weights['conv1d.weight']
        self.z = weights['in_proj_z.weight']
        self.a = weights['in_proj_a.weight']
        self.b = weights['in_proj_b.weight']
        self.dt = weights['dt_bias']
        self.log_rate = weights['A_log']
        self.norm = weights['norm.weight']
        self.out = weights['out_proj.weight']
        k, v = plan.key_heads*plan.key_dim, plan.value_heads*plan.value_dim
        h = self.qkv.shape[1]
        if (self.qkv.shape != (2*k+v, h) or self.conv.shape != (plan.channels, 1, plan.kernel)
                or self.z.shape != (v, h) or self.out.shape != (h, v)
                or self.a.shape != (plan.value_heads, h) or self.b.shape != self.a.shape
                or self.dt.shape != (plan.value_heads,) or self.log_rate.shape != self.dt.shape
                or self.norm.shape != (plan.value_dim,)):
            raise ValueError('inconsistent recurrent projection shapes')

    def __call__(self, x, history, matrix, checkpoint=None):
        p = self.plan
        # Keep only raw projection history. Convolve each new token exactly once.
        inputs = torch.cat((history, F.linear(x, self.qkv).T), dim=1)
        if len(x) <= 8:
            windows = inputs.unfold(-1, p.kernel, 1)
            mixed = F.silu((windows.float()*self.conv.float()).sum(-1).to(x.dtype)).T
        else:
            mixed = F.silu(F.conv1d(inputs, self.conv, groups=p.channels)).T
        history.copy_(inputs[:, 1-p.kernel:])
        if checkpoint is not None:
            checkpoint[0].copy_(inputs[:, 1:p.kernel])
        return self._delta(x, mixed, matrix, False, checkpoint)

    def batch(self, x, history, matrix):
        # One step for each independent slot. Never convolve across requests.
        raw = F.linear(x, self.qkv)
        inputs = torch.cat((history, raw.unsqueeze(-1)), dim=-1)
        history.copy_(inputs[..., 1:])
        mixed = F.silu((inputs.float()*self.conv[:, 0].float()).sum(-1).to(x.dtype))
        return self._delta(x, mixed, matrix, True)

    def pairs(self, x, history, matrix, rows, backup):
        # Interleaved [request, position] rows, one GEMM per projection.
        p = self.plan
        raw = F.linear(x,self.qkv).view(len(rows),2,-1).transpose(1,2)
        inputs = torch.cat((history.index_select(0,rows),raw),dim=-1)
        history.index_copy_(0,backup,inputs[...,1:p.kernel])
        history.index_copy_(0,rows,inputs[...,2:])
        windows = inputs.unfold(-1,p.kernel,1)
        mixed = F.silu((windows.float()*self.conv.float()).sum(-1).to(x.dtype))
        live = matrix.index_select(0,rows)
        result = self._delta(x,mixed.transpose(1,2).flatten(0,1),live,True,(matrix,backup))
        matrix.index_copy_(0,rows,live)
        return result

    def _delta(self, x, mixed, matrix, batch, checkpoint=None):
        p = self.plan
        k = p.key_heads*p.key_dim
        qk = mixed[:, :2*k].reshape(len(x), 2, p.key_heads, p.key_dim).float()
        qk = qk * torch.rsqrt(qk.square().sum(-1, keepdim=True) + 1e-6)
        if p.value_heads != p.key_heads:
            qk = qk.repeat_interleave(p.value_heads//p.key_heads, dim=2)
        query, key = qk.unbind(1)
        query = query / p.key_dim**0.5
        value = mixed[:, 2*k:].reshape(len(x), p.value_heads, p.value_dim).float()
        step = F.softplus(F.linear(x, self.a).float() + self.dt)
        decay = torch.exp(-self.log_rate.float().exp() * step)
        beta = F.linear(x, self.b).sigmoid().float()
        output = torch.empty_like(value)
        pairs = batch and checkpoint is not None
        steps = (slice(0,None,2),slice(1,None,2)) if pairs else ((slice(None),) if batch else range(len(x)))
        for i in steps:
            k_col = key[i].unsqueeze(-1)
            matrix.mul_(decay[i, ..., None, None])
            error = value[i] - (matrix * k_col).sum(-2)
            matrix.add_(k_col * (error * beta[i, ..., None]).unsqueeze(-2))
            if pairs and i.start==0:
                checkpoint[0].index_copy_(0,checkpoint[1],matrix)
            elif checkpoint is not None and i == 0:
                checkpoint[1].copy_(matrix)
            output[i] = (matrix * query[i].unsqueeze(-1)).sum(-2)
        output = output.to(x.dtype).float()
        norm = output * torch.rsqrt(output.square().mean(-1, keepdim=True) + self.eps)
        gated = (norm.to(x.dtype) * self.norm).flatten(1) * F.silu(F.linear(x, self.z).float())
        return F.linear(gated.to(x.dtype), self.out)
