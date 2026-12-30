"""Explicit dense activation storage across layers, buckets and prefill.

    Installed once before graph creation. CUDA replay contains only the selected
    kernels and fixed pointers; eager/capture forwards slice retained tensors.
"""
import torch
from torch import nn

from .activation_plan import dense_activation_plan
from .resource_runtime import BoundResourceSet, TensorSlotProvider
from .resource_plan import storage_report
from ember.models.dense_tp import PackedAttention, PackedMLP, FusedRMSNorm


class ArenaLinear(nn.Linear):
    def forward(self, value):
        rows = value.reshape(-1, self.in_features)
        output = self.output_buffer.narrow(0, 0, rows.shape[0])
        if self.bias is None:
            torch.mm(rows, self.weight.t(), out=output)
        else:
            torch.addmm(self.bias, rows, self.weight.t(), out=output)
        return output.view(*value.shape[:-1], self.out_features)


class ArenaMLP(PackedMLP):
    def forward(self, value):
        gate_up = self.gate_up_proj(value)
        activated = self.output_buffer.narrow(0, 0, gate_up.numel() // gate_up.shape[-1]).view(
            *gate_up.shape[:-1], self.down_proj.in_features)
        if self.fused:
            self.activate(gate_up, out=activated)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            # Match the original SiLU rounding before multiplication.
            torch.ops.aten.silu.out(gate, out=activated)
            torch.mul(activated, up, out=activated)
        return self.down_proj(activated)


class ArenaNorm(FusedRMSNorm):
    def forward(self, value):
        output = self.output_buffer.view(-1).narrow(0,0,value.numel()).view(-1,value.shape[-1])
        self.prepared.run(output,value.reshape(-1,value.shape[-1]),self.weight,self.eps)
        return output.view(value.shape)


class ArenaAttention(PackedAttention):
    def _paged_attention(self, attention, query, cache):
        output = self.output_buffer.narrow(0,0,query.shape[0]).view(query.shape)
        return attention.run(query,cache,out=output)


class ActivationArena:
    def __init__(self, model, max_tokens, scope, *, share=True, operator_resources=False, scratch=None):
        layers = model.model.layers
        if any(not isinstance(layer.self_attn, PackedAttention) or not isinstance(layer.mlp, PackedMLP)
               for layer in layers):
            raise ValueError('activation arena requires packed dense TP layers')
        if any(isinstance(layer.mlp, ArenaMLP) for layer in layers):
            raise ValueError('activation arena is already installed')
        if operator_resources and (not getattr(model,'greedy_output',False) or
                                   not hasattr(model,'prepared_norm')):
            raise ValueError('operator resources require the prepared-norm fastpath')
        parameter = next(model.parameters())
        self.max_tokens, self.modules, self.tensors = max_tokens, [], {}
        self.operator_resources = operator_resources
        self.operator_bindings = {}
        self.plan = dense_activation_plan(model.config, max_tokens,
            str(parameter.dtype).removeprefix('torch.'),share=share,operator_resources=operator_resources,
            query_view=hasattr(model, 'dense_ops') and model.dense_ops.query_view)
        self._allocate(scope, parameter, scratch)
        for index, layer in enumerate(layers):
            if layer.mlp.fused:
                if hasattr(model, 'dense_ops'):
                    layer.mlp.activate = model.dense_ops.activate
                else:
                    from flashinfer.activation import silu_and_mul
                    layer.mlp.activate = silu_and_mul
            bindings = [(layer.self_attn.qkv_proj,ArenaLinear,'qkv','torch.mm/addmm'),
                        (layer.mlp.gate_up_proj,ArenaLinear,'gate_up','torch.mm/addmm'),
                        (layer.mlp,ArenaMLP,'activated','silu_and_mul')]
            if operator_resources:
                bindings.append((layer.self_attn,ArenaAttention,'attention','paged_attention.run'))
                if index==0:
                    bindings.append((layer.input_layernorm,ArenaNorm,'input_norm','prepared_norm.run'))
                if model.config.qk_norm:
                    bindings.extend(((layer.self_attn.q_norm,ArenaNorm,'q_norm','prepared_norm.run'),
                                     (layer.self_attn.k_norm,ArenaNorm,'k_norm','prepared_norm.run')))
            for module, cls, kind, operation in bindings:
                self.modules.append((module, type(module)))
                if cls is ArenaLinear and hasattr(module, 'packed_operator'):
                    operation = module.packed_operator
                else:
                    module.__class__ = cls
                # Deliberately not a model buffer: this is disposable arena storage.
                name = f'activation.{index}.{kind}'
                module.output_buffer = self.tensors[name]
                self.operator_bindings[name] = {'operator':operation,'argument':'out',
                    'shape':list(module.output_buffer.shape),'dtype':str(parameter.dtype),
                    'active_extent':'leading rows for this invocation'}

    @classmethod
    def from_image(cls, contract, plan, scope, parameter, *, scratch=None):
        self = cls.__new__(cls)
        self.max_tokens = contract['max_tokens']
        self.modules, self.tensors = [], {}
        self.operator_resources = True
        self.operator_bindings = contract['operator_bindings']
        self.plan = plan
        self._allocate(scope, parameter, scratch)
        return self

    def _allocate(self, scope, parameter, scratch):
        self.scratch = scratch
        max_tokens = self.max_tokens
        provider = scratch.bind(self.plan) if scratch else TensorSlotProvider(str(parameter.device))
        self.bound = BoundResourceSet(self.plan, scope, provider)
        for resource in self.plan.resources:
            tensor, offset = self.bound.bind(resource.id)
            width = resource.storage.nbytes // max_tokens // parameter.element_size()
            start = offset // parameter.element_size()
            self.tensors[resource.id] = tensor[start:start + max_tokens * width].view(max_tokens, width)

    def description(self):
        result = {'version': 1, 'max_tokens': self.max_tokens, 'plan': self.plan.description()}
        if self.operator_resources:
            result.update(version=2,operator_bindings=self.operator_bindings,
                          completion_domain='serial-worker-stream',compute='existing-implementations')
        return result

    def report(self):
        return storage_report(self.plan)

    def register_resources(self, resources):
        resources.contract('activation_arena', self.description())
        if self.scratch:
            resources.contract('resident_scratch', self.scratch.plan)
        if self.operator_resources:
            resources.contract('operator_resources',{'version':1,'outputs':self.operator_bindings,
                'workspace':'existing-workspace-plan','metadata':'existing-step-resources',
                'inplace':['add-rmsnorm-input-and-residual','kv-write','row-reduction'],
                'opaque':['rope-output','backend-private-workspace','lm-head-local-logits']})
        for name, tensor in self.tensors.items():
            resources.tensor(name, tensor, owner='dense-activation')

    def pin_graph(self, bucket):
        self.bound.pin_graph(str(bucket), self.tensors)

    def unpin_graph(self, bucket):
        self.bound.unpin_graph(str(bucket))

    def close(self):
        self.bound.close()  # Reject while any graph still owns an arena address.
        for module, cls in self.modules:
            module.__class__ = cls
            del module.output_buffer
        self.modules.clear()
        self.tensors.clear()
        if self.scratch:
            self.scratch.close()
