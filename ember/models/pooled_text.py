"""Last-token tasks reuse the dense layers without allocating generation KV."""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .dense import Backbone
from .qwen3 import Qwen3Config
from .rope import rope_frequencies


class PooledText:
    def __init__(self, root, device, dtype, label_ids=None):
        config = Qwen3Config.from_directory(root)
        if label_ids and not config.tie_word_embeddings:
            raise ValueError('label projection requires tied vocabulary rows')
        with torch.device('meta'):
            self.body = Backbone(config)
        weights = {}
        for path in sorted(Path(root).glob('*.safetensors')):
            with safe_open(path, framework='pt') as f:
                for key in f.keys():
                    name = key.removeprefix('model.')
                    if name in weights:
                        raise ValueError('duplicate backbone weight')
                    weights[name] = f.get_tensor(key).to(device=device, dtype=dtype)
        self.body.load_state_dict(weights, strict=True, assign=True)
        self.body.eval().requires_grad_(False)
        self.freq = rope_frequencies(config, device=device)
        for layer in self.body.layers:
            layer.self_attn.inv_freq = self.freq
        self.labels = self.body.embed_tokens.weight[list(label_ids)].contiguous() if label_ids else None
        self.weights = dict(self.body.named_parameters())
        self.weights['frequency'] = self.freq
        if self.labels is not None:
            self.weights['labels'] = self.labels

    def forward(self, tokens, last):
        # Right padding is always in the causal future of every pooled position.
        b, n = tokens.shape
        body = self.body
        x = body.embed_tokens(tokens).flatten(0, 1)
        positions = torch.arange(n, device=x.device).repeat(b)
        for layer in body.layers:
            attn = layer.self_attn
            q, k, v = attn._qkv(layer.input_layernorm(x))
            def heads(t):
                return t.view(b*n, -1, attn.head_dim)
            q, k = attn._rope(attn.q_norm(heads(q)), attn.k_norm(heads(k)), positions)
            def rows(t):
                return t.view(b, n, -1, attn.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(rows(q), rows(k), rows(v), is_causal=True, enable_gqa=True)
            x = x + attn.o_proj(y.transpose(1, 2).reshape(b*n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        offsets = torch.arange(b, device=x.device)*n + last
        hidden = body.norm(x.index_select(0, offsets))
        if self.labels is None:
            return F.normalize(hidden.float(), dim=-1)
        return F.linear(hidden.float(), self.labels.float()).softmax(-1)[:, 1].contiguous()
