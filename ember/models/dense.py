"""Shared dense decoder with an explicit, external paged KV cache."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ember.cache.kv_cache import PagedKVStore
from .rope import rope_frequencies


@dataclass(frozen=True)
class DenseConfig:
    residual_in_fp32 = False
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool
    tie_word_embeddings: bool

    qk_norm: bool = True
    rope_scaling: dict | None = None
    weight_format: dict | None = None
    vision: dict | None = None

    @classmethod
    def from_directory(cls, model_dir):
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw):
        if raw.get("model_type") != cls.model_type:
            raise ValueError(f"expected a {cls.model_type} checkpoint")
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        kind = rope.get("rope_type", rope.get("type", "default"))
        if kind not in cls.rope_types:
            raise ValueError(f"unsupported {cls.model_type} RoPE: {kind}")
        if raw.get("hidden_act", "silu") != "silu" or not raw.get("is_causal", True):
            raise ValueError("dense execution requires causal attention and SiLU MLP")
        quant = raw.get("quantization_config") or None
        vision = raw.get('ember_vision')
        if quant or vision:
            from .adapter import check_features
            check_features(raw)
        if raw.get("num_experts") or raw.get("num_experts_per_tok"):
            raise ValueError("dense execution requires unquantized dense weights")
        if raw.get("mlp_bias") or (cls.model_type == 'llama' and raw.get('attention_bias')):
            raise ValueError("biased Llama projections are not supported")
        values = {key: int(raw[key]) for key in (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads")}
        if min(values.values()) <= 0:
            raise ValueError("model dimensions must be positive")
        head_dim = int(raw.get("head_dim", values["hidden_size"] // values["num_attention_heads"]))
        if "head_dim" not in raw and values["hidden_size"] % values["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by attention heads")
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("head_dim must be positive and even for RoPE")
        if values["num_attention_heads"] % values["num_key_value_heads"]:
            raise ValueError("attention heads must be divisible by KV heads")
        return cls(**values, head_dim=head_dim, weight_format=quant, vision=vision,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", cls.default_theta))),
            attention_bias=bool(raw.get("attention_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            rope_scaling=rope if kind != "default" else None)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class Attention(nn.Module):
    def __init__(self, config: DenseConfig):
        super().__init__()
        h, n, k, d = (config.hidden_size, config.num_attention_heads,
                       config.num_key_value_heads, config.head_dim)
        self.num_heads, self.num_kv_heads, self.head_dim = n, k, d
        self.q_proj = nn.Linear(h, n * d, bias=config.attention_bias)
        self.k_proj = nn.Linear(h, k * d, bias=config.attention_bias)
        self.v_proj = nn.Linear(h, k * d, bias=config.attention_bias)
        self.o_proj = nn.Linear(n * d, h, bias=False)
        self.q_norm = RMSNorm(d, config.rms_norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(d, config.rms_norm_eps) if config.qk_norm else nn.Identity()
        # LOAD binds real FP32 frequencies after to_empty. Meta arithmetic here
        # only constructs a discarded value and can import the compiler stack.
        frequencies = (torch.empty((config.head_dim + 1) // 2, dtype=torch.float32)
                       if self.q_proj.weight.is_meta else rope_frequencies(config))
        self.register_buffer("inv_freq", frequencies, persistent=False)

    def _qkv(self, x):
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    def _paged_attention(self, attention, query, cache):
        return attention.run(query,cache)

    def _rope(self, q, k, positions):
        angles = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        phases = torch.cat((angles, angles), dim=-1)
        cosine = phases.cos().to(q.dtype).unsqueeze(1)
        sine = phases.sin().to(q.dtype).unsqueeze(1)
        q = q * cosine + _rotate_half(q) * sine
        k = k * cosine + _rotate_half(k) * sine
        return q, k

    def forward(
        self, x: torch.Tensor, layer: int, positions: torch.Tensor,
        write_slots: torch.Tensor, context_slots: torch.Tensor,
        context_lengths: torch.Tensor, cache: PagedKVStore, decode_attention=None,
    ) -> torch.Tensor:
        batch = x.shape[0]
        q, k, v = self._qkv(x)
        q = self.q_norm(q.reshape(batch, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(batch, self.num_kv_heads, self.head_dim))
        v = v.reshape(batch, self.num_kv_heads, self.head_dim)
        q, k = self._rope(q, k, positions)
        cache.write(layer, write_slots, k, v)
        if decode_attention is not None:
            output = self._paged_attention(decode_attention,q,cache.paged(layer))
            return self.o_proj(output.reshape(batch, -1))
        keys, values = cache.read(layer, context_slots)
        repeat = self.num_heads // self.num_kv_heads
        keys = keys.repeat_interleave(repeat, dim=2).permute(0, 2, 1, 3)
        values = values.repeat_interleave(repeat, dim=2).permute(0, 2, 1, 3)
        scores = torch.einsum("bhd,bhld->bhl", q, keys) * (self.head_dim ** -0.5)
        valid = torch.arange(context_slots.shape[1], device=x.device).unsqueeze(0)
        length = context_lengths.unsqueeze(1)
        invalid = valid >= length
        if cache.windows and cache.windows[layer]:
            invalid |= valid < length - cache.windows[layer]
        scores = scores.masked_fill(invalid.unsqueeze(1),torch.finfo(scores.dtype).min)
        attention = F.softmax(scores.float(), dim=-1).to(q.dtype)
        output = torch.einsum("bhl,bhld->bhd", attention, values)
        return self.o_proj(output.reshape(batch, -1))

    def prefill(self, x: torch.Tensor, layer: int, positions: torch.Tensor,
                slots: torch.Tensor, cache: PagedKVStore) -> torch.Tensor:
        """Causal multi-token attention for one newly admitted prompt."""
        length = x.shape[0]
        q, k, v = self._qkv(x)
        q = self.q_norm(q.reshape(length, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(length, self.num_kv_heads, self.head_dim))
        v = v.reshape(length, self.num_kv_heads, self.head_dim)
        q, k = self._rope(q, k, positions)
        cache.write(layer, slots, k, v)
        mask = None
        if cache.windows and cache.windows[layer]:
            row = torch.arange(length,device=x.device)
            distance = row[:,None]-row[None,:]
            mask = (distance>=0) & (distance<cache.windows[layer])
        output = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask, is_causal=mask is None, enable_gqa=True,
        )
        return self.o_proj(output.squeeze(0).transpose(0, 1).reshape(length, -1))

    def prefill_chunk(self, x: torch.Tensor, layer: int, positions: torch.Tensor,
                      slots: torch.Tensor, past_slots: torch.Tensor,
                      cache: PagedKVStore, prefill_attention=None) -> torch.Tensor:
        """Attend to prior KV plus a causal chunk, then write this chunk's KV."""
        length = x.shape[0]
        past_length = past_slots.numel()
        q, k, v = self._qkv(x)
        q = self.q_norm(q.reshape(length, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(length, self.num_kv_heads, self.head_dim))
        v = v.reshape(length, self.num_kv_heads, self.head_dim)
        q, k = self._rope(q, k, positions)
        if prefill_attention is not None:
            cache.write(layer, slots, k, v)
            output = self._paged_attention(prefill_attention,q,cache.paged(layer))
            return self.o_proj(output.reshape(length, -1))
        if past_length:
            past_k, past_v = (t[0] for t in cache.read(layer,past_slots[None,:]))
            keys = torch.cat((past_k, k), dim=0)
            values = torch.cat((past_v, v), dim=0)
            query_positions = torch.arange(length, device=x.device).unsqueeze(1) + past_length
            key_positions = torch.arange(past_length + length, device=x.device).unsqueeze(0)
            causal_mask = key_positions <= query_positions
        else:
            keys, values, causal_mask = k, v, None
        if cache.windows and cache.windows[layer]:
            delta = positions[:,None] - torch.arange(past_length+length,device=x.device)[None,:]
            causal_mask = (delta>=0) & (delta<cache.windows[layer])
        cache.write(layer, slots, k, v)
        output = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            attn_mask=causal_mask, is_causal=causal_mask is None, enable_gqa=True,
        )
        return self.o_proj(output.squeeze(0).transpose(0, 1).reshape(length, -1))


class MLP(nn.Module):
    def __init__(self, config: DenseConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: DenseConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, index, positions, write_slots, context_slots, context_lengths, cache, decode_attention=None):
        x = x + self.self_attn(
            self.input_layernorm(x), index, positions, write_slots,
            context_slots, context_lengths, cache, decode_attention,
        )
        hidden = self.post_attention_layernorm(x)
        return x + (self.mlp.forward_decode(hidden) if getattr(self.mlp, 'attention_dp', False)
                    else self.mlp(hidden))

    def prefill(self, x, index, positions, slots, cache):
        x = x + self.self_attn.prefill(
            self.input_layernorm(x), index, positions, slots, cache,
        )
        hidden = self.post_attention_layernorm(x)
        return x + (self.mlp.forward_prefill(hidden) if getattr(self.mlp, 'eager_prefill', False)
                    else self.mlp(hidden))

    def prefill_chunk(self, x, index, positions, slots, past_slots, cache, prefill_attention=None):
        x = x + self.self_attn.prefill_chunk(
            self.input_layernorm(x), index, positions, slots, past_slots, cache,
            prefill_attention,
        )
        hidden = self.post_attention_layernorm(x)
        return x + (self.mlp.forward_prefill(hidden) if getattr(self.mlp, 'eager_prefill', False)
                    else self.mlp(hidden))


class CheckpointEmbedding(nn.Embedding):
    def reset_parameters(self):
        if not self.weight.is_meta:
            super().reset_parameters()


class Backbone(nn.Module):
    def __init__(self, config: DenseConfig):
        super().__init__()
        self.embed_tokens = CheckpointEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, token_ids, positions, write_slots, context_slots, context_lengths, cache, decode_attention=None):
        x = self.embed_tokens(token_ids)
        for index, layer in enumerate(self.layers):
            x = layer(x, index, positions, write_slots, context_slots, context_lengths, cache, decode_attention)
        return self.norm(x)

    def prefill(self, token_ids, slots, cache):
        x = self.embed_tokens(token_ids)
        positions = torch.arange(len(token_ids), device=token_ids.device)
        for index, layer in enumerate(self.layers):
            x = layer.prefill(x, index, positions, slots, cache)
        return self.norm(x)

    def prefill_chunk(self, token_ids, slots, past_slots, cache, prefill_attention=None, positions=None):
        x = self.embed_tokens(token_ids)
        start = past_slots.numel()
        if positions is None:
            positions = torch.arange(start, start + len(token_ids), device=token_ids.device)
        for index, layer in enumerate(self.layers):
            x = layer.prefill_chunk(x, index, positions, slots, past_slots, cache,
                                    prefill_attention)
        return self.norm(x)


class DenseForCausalLM(nn.Module):
    prefill_kv_only = False

    def output_contract(self):
        return {'version': 1, 'result': 'token_ids', 'dtype': 'int64',
                'vocab_size': self.config.vocab_size, 'projection': 'replicated',
                'cuda_reduction': 'torch-argmax',
                'completion_domain': 'serial-worker',
                'content_lifetime': 'until-next-worker-execution'}

    def __init__(self, config: DenseConfig, *, backbone_type=Backbone):
        super().__init__()
        self.config = config
        self.model = backbone_type(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _project(self, hidden, greedy, *, bucket_candidates=False):
        logits = self.lm_head(hidden)
        return logits.argmax(dim=-1) if greedy else logits

    def forward(self, token_ids, positions, write_slots, context_slots, context_lengths, cache, decode_attention=None,
                *, greedy=False):
        return self._project(self.model(
            token_ids, positions, write_slots, context_slots, context_lengths, cache, decode_attention,
        ), greedy)

    def prefill(self, token_ids, slots, cache):
        return self.lm_head(self.model.prefill(token_ids, slots, cache)[-1])

    def prefill_chunk(self, token_ids, slots, past_slots, cache, *, sample: bool,
                      prefill_attention=None, positions=None, greedy=False):
        hidden = self.model.prefill_chunk(token_ids, slots, past_slots, cache,
                                          prefill_attention, positions=positions)
        return self._project(hidden[-1], greedy) if sample else None

    def prefill_batch(self, token_ids, positions, slots, cache, attention, sample_rows, *, greedy=False,
                      bucket_candidates=False):
        if self.prefill_kv_only and attention is not None and sample_rows.numel()==0:
            return self.model.prefill_chunk(token_ids,slots,slots[:0],cache,attention,
                                            positions=positions,kv_only=True)
        hidden = self.model.prefill_chunk(token_ids, slots, slots[:0], cache,
                                          attention, positions=positions)
        return self._project(hidden.index_select(0, sample_rows), greedy,
                             bucket_candidates=bucket_candidates) if sample_rows.numel() else None


def load_dense(
    model_dir: str | Path, config: DenseConfig, *, dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> DenseForCausalLM:
    """Load local safetensors in shard order without a second device copy."""
    from safetensors import safe_open

    model_dir = Path(model_dir)
    if config.weight_format or config.vision:
        raise ValueError('prepared quantized or image models require the distributed worker engine')
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors checkpoint found in {model_dir}")
    with torch.device("meta"):
        model = DenseForCausalLM(config)
    # Convert on the meta device, avoiding a temporary full-precision device copy.
    model = model.to(dtype=dtype).to_empty(device=device)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    # to_empty deliberately discards all buffer contents, including RoPE frequencies.
    for layer in model.model.layers:
        attention = layer.self_attn
        frequencies = rope_frequencies(config, device=device)
        attention.inv_freq = frequencies
    parameters = dict(model.named_parameters())
    loaded: set[str] = set()
    with torch.no_grad():
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as shard:
                for source_name in shard.keys():
                    name = (
                        "model.embed_tokens.weight"
                        if config.tie_word_embeddings and source_name == "lm_head.weight"
                        else source_name
                    )
                    if name not in parameters:
                        raise ValueError(f"unexpected checkpoint tensor: {source_name}")
                    tensor = shard.get_tensor(source_name)
                    if tuple(tensor.shape) != tuple(parameters[name].shape):
                        raise ValueError(f"shape mismatch for {name}")
                    parameters[name].copy_(tensor)
                    loaded.add(name)
    missing = set(parameters) - loaded
    if missing:
        raise ValueError(f"missing checkpoint tensors: {sorted(missing)[:8]}")
    return model.eval()
