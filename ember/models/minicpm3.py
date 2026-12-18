"""MiniCPM3 projections and depth-scaled residuals on Ember's shared TP engine."""
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from ember.cache.latent import AbsorbedAttention, LatentLayout
from .dense import Backbone, DenseConfig, DenseForCausalLM, RMSNorm, _rotate_half
from .tp_fastpath import VocabParallelModel


@dataclass(frozen=True)
class MiniCPM3Config(DenseConfig):
    model_type = 'minicpm3'
    rope_types = ('default','longrope')
    default_theta = 10000.
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    scale_emb: float = 1.
    scale_depth: float = 1.
    dim_model_base: int = 0

    @classmethod
    def from_dict(cls,raw):
        base = super().from_dict(raw)
        dims = {k:int(raw[k]) for k in ('q_lora_rank','kv_lora_rank','qk_nope_head_dim',
                                        'qk_rope_head_dim','dim_model_base')}
        r = dims['qk_rope_head_dim']
        if (min(dims.values())<=0 or r%2 or base.attention_bias or base.weight_format or base.vision or
                base.num_key_value_heads!=base.num_attention_heads or
                base.head_dim*base.num_attention_heads!=base.hidden_size):
            raise ValueError('invalid MiniCPM3 MLA geometry or unsupported projections')
        scaling = base.rope_scaling
        if scaling and (scaling['short_factor']!=scaling['long_factor']
                or len(scaling['short_factor'])!=r//2 or min(scaling['short_factor'])<=0
                or scaling['original_max_position_embeddings']!=raw['max_position_embeddings']):
            raise ValueError('MiniCPM3 requires static LongRoPE factors')
        return replace(base,**dims,qk_norm=False,scale_emb=float(raw['scale_emb']),
                       scale_depth=float(raw['scale_depth']),tie_word_embeddings=raw.get('tie_word_embeddings',True))

    def latent_layout(self,blocks,page_size,dtype):
        return LatentLayout(self.num_hidden_layers,blocks,page_size,self.num_attention_heads,
            self.kv_lora_rank,self.qk_rope_head_dim,self.qk_nope_head_dim,self.head_dim,dtype,
            rope_storage=64*math.ceil(self.qk_rope_head_dim/64))


class MiniCPMAttention(nn.Module):
    def __init__(self,c):
        super().__init__()
        h,a,b = c.hidden_size,c.q_lora_rank,c.kv_lora_rank
        self.heads,self.nope,self.rope,self.width = (c.num_attention_heads,c.qk_nope_head_dim,
                                                     c.qk_rope_head_dim,c.head_dim)
        self.q_a_proj = nn.Linear(h,a,bias=False)
        self.q_a_layernorm = RMSNorm(a,1e-6)
        self.q_b_proj = nn.Linear(a,self.heads*(self.nope+self.rope),bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(h,b+self.rope,bias=False)
        self.kv_a_layernorm = RMSNorm(b,1e-6)
        self.kv_b_proj = nn.Linear(b,self.heads*(self.nope+self.width),bias=False)
        self.o_proj = nn.Linear(self.heads*self.width,h,bias=False)
        self.register_buffer('inv_freq',torch.empty(self.rope//2),persistent=False)

    def bind(self,c,device,*,frequency=True):
        # Derive views after packed storage exists. SAVE and LOAD share the same offsets.
        layout = c.latent_layout(2,1,str(self.kv_b_proj.weight.dtype).split('.')[-1])
        weight = self.kv_b_proj.weight.view(self.heads,self.nope+self.width,-1)
        u,v = weight.split((self.nope,self.width),dim=1)
        self.absorbed = AbsorbedAttention(layout,u,v)
        self.pad = layout.rope_storage-self.rope
        if not frequency:
            self.inv_freq = None
            return
        inv = c.rope_theta**(-torch.arange(0,self.rope,2,dtype=torch.float32,device=device)/self.rope)
        if c.rope_scaling:
            inv = inv/torch.tensor(c.rope_scaling['short_factor'],device=device)
        self.inv_freq = inv

    def _attention(self,x,layer,positions,slots,cache,plan,context=None):
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))).view(len(x),self.heads,-1)
        q,qr = q.split((self.nope,self.rope),dim=-1)
        c,kr = self.kv_a_proj_with_mqa(x).split((self.kv_b_proj.in_features,self.rope),dim=-1)
        c = self.kv_a_layernorm(c)
        if isinstance(positions,tuple):
            prepare,angles,writes = positions
            qr = prepare(qr,kr,c,angles,writes,cache,layer)
        else:
            angles = positions.float()[:,None]*self.inv_freq
            phase = torch.cat((angles,angles),-1)[:,None]
            co,si = phase.cos(),phase.sin()
            def rotate(t):
                data = t.float()
                return F.pad((data*co+_rotate_half(data)*si).to(x.dtype),(0,self.pad))
            qr,kr = rotate(qr),rotate(kr[:,None]).squeeze(1)
            cache.write(layer,slots,c,kr)
        if plan is None:
            plan = cache.reference(positions,slots,context)
        y = self.absorbed(q,qr,cache.paged(layer),plan)
        return self.o_proj(y.flatten(1))

    def forward(self,x,layer,positions,slots,context_slots,lengths,cache,decode_attention=None):
        return self._attention(x,layer,positions,slots,cache,decode_attention,(context_slots,lengths))

    def prefill_chunk(self,x,layer,positions,slots,past,cache,prefill_attention=None):
        return self._attention(x,layer,positions,slots,cache,prefill_attention,past)

    def prefill(self,x,layer,positions,slots,cache):
        return self._attention(x,layer,positions,slots,cache,None)


class MiniCPMBackbone(Backbone):
    fuse_mla = False
    mla_kernel = None

    def __init__(self,c):
        super().__init__(c)
        self.embedding_scale = c.scale_emb
        self.depth_scale = c.scale_depth/math.sqrt(c.num_hidden_layers)
        self.output_scale = c.hidden_size/c.dim_model_base

    def _run(self,tokens,method,args):
        x = self.embed_tokens(tokens)*self.embedding_scale
        if self.fuse_mla:
            phase = args[0].float()[:,None]*self.layers[0].self_attn.inv_freq
            phase = torch.cat((phase,phase),-1)
            if self.mla_kernel is None:
                from .mla_prepare import prepare
                self.mla_kernel = prepare
            # The split planes share a page-major row index across layers.
            mapper = getattr(self,'mla_slots',None)
            writes = mapper(args[1]) if mapper else args[1]
            args = ((self.mla_kernel,(phase.cos(),phase.sin()),writes),*args[1:])
        for i,layer in enumerate(self.layers):
            y = getattr(layer.self_attn,method)(layer.input_layernorm(x),i,*args)
            x = x+y*self.depth_scale
            x = x+layer.mlp(layer.post_attention_layernorm(x))*self.depth_scale
        return self.norm(x)/self.output_scale

    def forward(self,tokens,positions,slots,contexts,lengths,cache,decode_attention=None):
        return self._run(tokens,'forward',(positions,slots,contexts,lengths,cache,decode_attention))

    def prefill(self,tokens,slots,cache):
        return self._run(tokens,'prefill',(torch.arange(len(tokens),device=tokens.device),slots,cache))

    def prefill_chunk(self,tokens,slots,past,cache,prefill_attention=None,positions=None):
        if positions is None:
            positions = torch.arange(past.numel(),past.numel()+len(tokens),device=tokens.device)
        return self._run(tokens,'prefill_chunk',(positions,slots,past,cache,prefill_attention))


def bind_latent_layers(model,device,*,shared):
    for i,layer in enumerate(model.model.layers):
        layer.self_attn.bind(model.config,device,frequency=(not shared or i==0))


def build(config,collective,fastpath,fused):
    if fastpath:
        model = VocabParallelModel(config,collective,fused,backbone_type=MiniCPMBackbone)
    else:
        model = DenseForCausalLM(config,backbone_type=MiniCPMBackbone)
    for layer in model.model.layers:
        layer.self_attn = MiniCPMAttention(config)
    return model
