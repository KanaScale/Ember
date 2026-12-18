"""Lower a split-MLA decoder to role-ordered operands in the shared execution image.

Only SAVE inspects modules. LOAD uses trusted local operators with the same
methods as eager execution and binds the archived tensor aliases directly.
"""
from types import SimpleNamespace as Node
import torch
from torch.nn import functional as F

from .image_ops import BoundImage, Embedding, Head
from ember.models.dense import RMSNorm
from ember.models.dense_tp import RowParallelLinear, PackedMLP, FusedRMSNorm
from ember.models.minicpm3 import MiniCPMAttention, MiniCPMBackbone, MiniCPM3Config, bind_latent_layers

FAMILY = 'split-mla-v1'


def lower(model):
    names = {id(t):name for name,t in model.named_parameters(remove_duplicate=False)}
    def ref(op):
        return names[id(op.weight)]
    if not model.model.fuse_mla or not model.greedy_output:
        raise ValueError('split MLA image requires fused rotary and a sharded vocabulary')
    blocks = []
    for layer in model.model.layers:
        a,m = layer.self_attn,layer.mlp
        if not (isinstance(a,MiniCPMAttention) and m.fused and
                all(getattr(t,'direct_reduce',True) for t in (a.o_proj,m.down_proj))):
            raise ValueError('unsupported split MLA instruction')
        blocks.append(list(map(ref,(layer.input_layernorm,a.q_a_proj,a.q_a_layernorm,a.q_b_proj,
                         a.kv_a_proj_with_mqa,a.kv_a_layernorm,a.kv_b_proj,a.o_proj,
                         layer.post_attention_layernorm,m.gate_up_proj,m.down_proj))))
    return dict(embedding=ref(model.model.embed_tokens),start=model.model.embed_tokens.start,
                final_norm=ref(model.model.norm),head=ref(model.lm_head),blocks=blocks,
                projection_eps=model.model.layers[0].self_attn.q_a_layernorm.eps)


class Linear(Node):
    bias = None
    def __call__(self,x):
        return F.linear(x,self.weight)


class Reduce(Linear):
    direct_reduce = True
    __call__ = RowParallelLinear.forward


class Norm(Node):
    __call__ = RMSNorm.forward


class HiddenNorm(Node):
    __call__ = FusedRMSNorm.forward


class Gated(Node):
    fused = True
    __call__ = PackedMLP.forward


class Attention(Node):
    bind = MiniCPMAttention.bind
    _attention = MiniCPMAttention._attention
    forward = MiniCPMAttention.forward
    prefill_chunk = MiniCPMAttention.prefill_chunk
    prefill = MiniCPMAttention.prefill


class Stack(Node):
    fuse_mla = True
    mla_kernel = None
    _run = MiniCPMBackbone._run
    __call__ = MiniCPMBackbone.forward
    prefill_chunk = MiniCPMBackbone.prefill_chunk
    prefill = MiniCPMBackbone.prefill


class SplitImage(BoundImage):
    prefill_kv_only = False

    def __init__(self,image,layout,group,device='cuda',norm=None):
        from ember.models.prepared_norm import PreparedNorm
        p = image.program
        self.program,self.weight_layout = p,layout
        self.config = c = MiniCPM3Config(**p['model'])
        self.weights = w = layout.tensors()
        self.prepared_norm = norm or PreparedNorm(device,exact_cute=True)
        def hidden(t):
            return HiddenNorm(weight=t,eps=c.rms_norm_eps,prepared=self.prepared_norm)
        def project(t):
            return Reduce(weight=t,collective=group) if group.world_size>1 else Linear(weight=t)
        def small(t):
            return Norm(weight=t,eps=p['projection_eps'])
        layers = []
        for row in p['blocks']:
            pre,qa,qn,qb,ka,kn,kb,o,post,up,down = (w[name] for name in row)
            attention = Attention(heads=c.num_attention_heads,nope=c.qk_nope_head_dim,
                rope=c.qk_rope_head_dim,width=c.head_dim,q_a_proj=Linear(weight=qa),
                q_a_layernorm=small(qn),q_b_proj=Linear(weight=qb),
                kv_a_proj_with_mqa=Linear(weight=ka),kv_a_layernorm=small(kn),
                kv_b_proj=Linear(weight=kb,in_features=c.kv_lora_rank),o_proj=project(o))
            layers.append(Node(input_layernorm=hidden(pre),self_attn=attention,
                post_attention_layernorm=hidden(post),mlp=Gated(gate_up_proj=Linear(weight=up),
                                                               down_proj=project(down))))
        table = w[p['embedding']]
        embed = Embedding(weight=table,collective=group,start=p['start'],num_embeddings=table.shape[0])
        self.model = Stack(layers=layers,embed_tokens=embed,norm=hidden(w[p['final_norm']]),
            embedding_scale=c.scale_emb,depth_scale=c.scale_depth/c.num_hidden_layers**.5,
            output_scale=c.hidden_size/c.dim_model_base)
        head = w[p['head']]
        self.lm_head = Head(weight=head,out_features=head.shape[0],vocab_size=c.vocab_size,collective=group)
        bind_latent_layers(self,device,shared=True)

    def named_buffers(self,*,remove_duplicate=False):
        yield 'model.layers.0.self_attn.inv_freq',self.model.layers[0].self_attn.inv_freq

    def report(self):
        return dict(super().report(),format=FAMILY)
