"""Weight-only decoder projections sharing the dense TP linear interface."""
import torch
from torch import nn
from torch.nn import functional as F


def unpack(weight, scales, zeros, kind, group, dtype):
    if kind == 'fp8':
        x = weight.view(torch.float8_e4m3fn).float()
    elif kind == 'int8':
        x = weight.float() - 128
    else:
        x = torch.stack((weight & 15, weight >> 4), -1).flatten(1).float()
    x = x.view(weight.shape[0], -1, group)
    if kind == 'int4':
        x.sub_(8)
    elif zeros is not None:
        x.sub_(zeros.unsqueeze(-1))
    return x.mul_(scales.float().unsqueeze(-1)).flatten(1).to(dtype)


class WeightOnlyLinear(nn.Module):
    def __init__(self, source, plan):
        super().__init__()
        self.in_features, self.out_features = source.in_features, source.out_features
        self.kind = plan['format']
        self.group = plan['group_size']
        self.fp8 = self.kind == 'fp8'
        self.byte = self.fp8 or self.kind == 'int8'
        self.fused = self.group % 32 == 0 and not self.fp8
        self.collective = getattr(source, 'collective', None)
        self.bias = source.bias
        self.direct = getattr(source, 'direct_reduce', False) and hasattr(self.collective, '_finish_reduce')
        self.packed_operator = 'ember.weight_only.' + self.kind
        pack = 1 if self.byte else 2
        if self.in_features % self.group or self.group % pack:
            raise ValueError('quantization groups must align with TP-local input columns')

        def parameter(divisor, dtype):
            data = torch.empty(self.out_features, self.in_features // divisor,
                               dtype=dtype, device=source.weight.device)
            return nn.Parameter(data, requires_grad=False)
        self.weight = parameter(pack, torch.uint8)
        self.scales = parameter(self.group, torch.bfloat16)
        self.zeros = parameter(self.group, torch.uint8) if self.kind in ('awq', 'gptq') else None

    def project(self,x,out):
        from .weight_only_kernel import linear
        return linear(x,self.weight,self.scales,self.zeros,self.group,self.byte,out,fp8=self.fp8)

    def forward(self, x, *, update=None):
        out = getattr(self, 'output_buffer', None)
        shape = (*x.shape[:-1], self.out_features)
        rows = x.numel() // self.in_features
        if self.direct:
            out = self.collective.buffer[:rows * self.out_features].view(shape)
        elif out is not None:
            out = out[:rows].view(shape)
        if x.is_cuda and self.fused:
            y = self.project(x,out)
            if self.bias is not None:
                y.add_(self.bias)
        else:
            # Also the CPU numerical reference. No decoded matrix survives the call.
            w = unpack(self.weight, self.scales, self.zeros, self.kind, self.group, x.dtype)
            y = F.linear(x, w, self.bias)
            if out is not None:
                out.copy_(y)
                y = out
        if update is not None:
            update(x,y)
        if self.direct:
            c = self.collective
            # Fused decode lets the following ReduceNorm consume unreduced partials.
            if c.linear_reduce == c.linear_unreduced:
                return y
            return c._finish_reduce(y.view(rows, self.out_features), shape, borrow=c.borrow_reduce_output)
        return self.collective.all_reduce(y) if self.collective is not None else y


class ActivationQuantizedLinear(WeightOnlyLinear):
    def project(self,x,out):
        from .w8a8_kernel import linear
        return linear(x,self.weight,self.scales,self.group,self.fp8,out)


def bind_w8a8(model):
    modules = [m for m in model.modules() if isinstance(m,WeightOnlyLinear)]
    if not modules or not all(m.byte and m.fused for m in modules):
        raise ValueError('no matching native W8A8 backend on this device')
    for m in modules:
        m.__class__ = ActivationQuantizedLinear
        m.packed_operator = 'ember.w8a8.'+m.kind+'.v1'
    return dict(version=1,kind=modules[0].kind,group=modules[0].group,projections=len(modules))


def bind(model, plan):
    for block in model.model.layers:
        for owner, names in ((block.self_attn, ('qkv_proj', 'o_proj') if hasattr(block.self_attn, 'qkv_proj')
                              else ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                             (block.mlp, ('gate_up_proj', 'down_proj') if hasattr(block.mlp, 'gate_up_proj')
                              else ('gate_proj', 'up_proj', 'down_proj'))):
            for name in names:
                setattr(owner, name, WeightOnlyLinear(getattr(owner, name), plan))
