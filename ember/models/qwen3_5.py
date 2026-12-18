"""Qwen3.5 text-only graph and eager binding for the synchronous recurrent scheduler."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ember.cache.recurrent import RecurrentPlan
from .dense import _rotate_half
from .gated_delta import GatedDelta


def _norm(x, delta, eps):
    return F.rms_norm(x.float(), (x.shape[-1],), 1 + delta.float(), eps).to(x.dtype)


class _GatedAttention:
    def __init__(self, cfg, weights, index):
        self.index = index  # Dense index in the full-attention KV store.
        self.width = cfg['head_dim']
        self.eps = cfg['rms_norm_eps']
        self.q, self.k, self.v, self.o = [weights[t+'_proj.weight'] for t in 'qkvo']
        self.q_norm, self.k_norm = weights['q_norm.weight'], weights['k_norm.weight']

    def __call__(self, x, rope, slots, past, cache, mask=None):
        n, d = len(x), self.width
        q, gate = F.linear(x, self.q).view(n, -1, 2*d).chunk(2, -1)
        k = F.linear(x, self.k).view(n, -1, d)
        v = F.linear(x, self.v).view(n, -1, d)
        cos, sin = rope

        def rotate(t, weight):
            full = _norm(t, weight, self.eps)
            part = full[..., :cos.size(-1)]
            return torch.cat((part*cos + _rotate_half(part)*sin, full[..., cos.size(-1):]), -1)

        q, k = rotate(q, self.q_norm), rotate(k, self.k_norm)
        cache.write(self.index, slots, k, v)
        if mask is not None:
            # Graph packet includes the current write and uses page zero for padding.
            if past.ndim == 2:
                k, v = cache.read(self.index, past)
                if mask.ndim==3:
                    query = q.view(len(past),2,-1,d).transpose(1,2)
                    out = F.scaled_dot_product_attention(query,k.transpose(1,2),v.transpose(1,2),
                        attn_mask=mask[:,None],enable_gqa=True)
                    out = out.transpose(1,2).reshape_as(q)
                else:
                    out = F.scaled_dot_product_attention(q[:, :, None], k.transpose(1, 2), v.transpose(1, 2),
                        attn_mask=mask[:, None, None], enable_gqa=True).squeeze(2)
                return F.linear((out*gate.sigmoid()).flatten(1), self.o)
            k, v = (a[0] for a in cache.read(self.index, past[None]))
        elif len(past):
            pk, pv = cache.read(self.index, past[None])
            k, v = torch.cat((pk[0], k)), torch.cat((pv[0], v))
            mask = torch.arange(len(k), device=x.device) <= len(past)+torch.arange(n, device=x.device)[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1),
            k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask, is_causal=mask is None, enable_gqa=True)
        return F.linear((out.transpose(0, 1) * gate.sigmoid()).flatten(1), self.o)


class Qwen35Text:
    """One unpadded chunk. Full attention pages and recurrent slots advance together."""
    def __init__(self, cfg, weights, plan, collective=None):
        self.collective = collective
        rope = cfg['rope_parameters']
        if (cfg.get('hidden_act', 'silu') != 'silu' or cfg.get('attention_bias')
                or not cfg.get('attn_output_gate', True) or rope['rope_type'] != 'default'
                or set(cfg['layer_types']) != {'linear_attention', 'full_attention'}
                or len(cfg['layer_types']) != cfg['num_hidden_layers']):
            raise ValueError('unsupported hybrid text configuration')
        self.weights = weights
        self.embed = weights['embed_tokens.weight']
        self.head = self.embed if cfg['tie_word_embeddings'] else weights['lm_head.weight']
        self.final = weights['norm.weight']
        self.eps = cfg['rms_norm_eps']
        dim = int(cfg['head_dim']*rope['partial_rotary_factor'])
        if dim < 2 or dim % 2 or dim > cfg['head_dim']:
            raise ValueError('invalid partial RoPE width')
        self.sections = rope.get('mrope_section')
        self.inv_freq = rope['rope_theta'] ** (-torch.arange(0, dim, 2, device=self.embed.device).float()/dim)
        self.layers, self.full_layers = [], 0
        self.plan = plan
        self.linear_index = {layer: i for i, layer in enumerate(plan.layers)}
        if plan != RecurrentPlan.from_config(cfg, plan.slots, plan.checkpoints, tp=collective.world_size if collective else 1, dtype=str(self.embed.dtype).split('.')[-1]):
            raise ValueError('state plan differs from text backbone')
        for i, kind in enumerate(cfg['layer_types']):
            prefix = f'layers.{i}.'
            w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
            if kind == 'linear_attention':
                op = GatedDelta(plan, {k.removeprefix('linear_attn.'): v for k, v in w.items() if k.startswith('linear_attn.')}, self.eps)
            else:
                op = _GatedAttention(cfg, {k.removeprefix('self_attn.'): v for k, v in w.items() if k.startswith('self_attn.')},
                                     self.full_layers)
                self.full_layers += 1
            self.layers.append((op, w['input_layernorm.weight'], w['post_attention_layernorm.weight'],
                                w['mlp.gate_proj.weight'], w['mlp.up_proj.weight'], w['mlp.down_proj.weight']))

    @classmethod
    def from_directory(cls, directory, slots, checkpoints=0, *, device='cpu', dtype=torch.float32, saved=None, collective=None, slices=None, restore=False):
        from safetensors import safe_open
        root = Path(directory)
        cfg = json.loads((root/'config.json').read_text())['text_config']
        plan = (RecurrentPlan.restore(saved) if saved is not None else
                RecurrentPlan.from_config(cfg, slots, checkpoints, tp=collective.world_size if collective else 1,dtype=str(dtype).split('.')[-1]))
        if (slots, checkpoints) != (plan.slots, plan.checkpoints):
            raise ValueError('recurrent capacity differs from SAVE')
        prefix = 'model.language_model.'
        weights = {}
        for path in sorted(root.glob('*.safetensors')):
            with safe_open(path, framework='pt') as shard:
                for name in shard.keys():
                    if name.startswith(prefix) or name == 'lm_head.weight':
                        key = name.removeprefix(prefix)
                        if collective is None:
                            t = shard.get_tensor(name)
                        else:
                            from ember.weights.hybrid_slices import ranges,load_local
                            view = shard.get_slice(name)
                            if not restore:
                                slices[key] = ranges(key,view.get_shape(),cfg,collective.rank,collective.world_size)
                            t = load_local(view,slices[key])
                        target = torch.float32 if key.endswith(('A_log', 'linear_attn.norm.weight')) else dtype
                        weights[key] = t.to(device=device, dtype=target)
        if not weights:
            raise FileNotFoundError('no Qwen3.5 text weights in checkpoint')
        return cls(cfg, weights, plan,collective)

    @torch.inference_mode()
    def forward_chunk(self, request, tokens, slots, past, cache, state, *, all_logits=False):
        if state.plan != self.plan or cache.geometry.layers != self.full_layers:
            raise ValueError('incompatible hybrid cache')
        pos = torch.arange(len(past), len(past)+len(tokens), device=tokens.device)
        return self._forward(tokens, slots, past, cache, pos,
            lambda i, op, y: state.update(request, len(past), i, op, y), all_logits=all_logits)

    def run_packet(self, data, cache, state, prefill, *, scores=False, past=None):
        # Prefill advances one sequence by T. Decode advances B sequences by one.
        rows = data[:1, 3] if prefill else data[:, 3]
        def apply(i, op, x):
            layer = self.linear_index[i]
            h, m = state.history[:, layer], state.matrix[:, layer]
            hist, mat = h.index_select(0, rows), m.index_select(0, rows)
            output = op(x, hist[0], mat[0]) if prefill else op.batch(x, hist, mat)
            h.index_copy_(0, rows, hist)
            m.index_copy_(0, rows, mat)
            return output
        if past is None:
            past = data[-1, 5:] if prefill else data[:, 5:]
        mask = torch.arange(past.size(-1), device=data.device)[None] <= data[:, 1:2]
        logits = self._forward(data[:, 0], data[:, 2], past, cache, data[:, 4], apply, mask,
                               all_logits=not prefill)
        return logits.view(-1,logits.size(-1)) if scores else logits.argmax(-1).view(-1)

    def decode(self, packet, cache, state):
        # [token, absolute position, write slot, request slot, padded context...]
        row = packet[3:4]
        def apply(i, op, x):
            layer = self.linear_index[i]
            h, m = state.history[:, layer], state.matrix[:, layer]
            history, matrix = h.index_select(0, row), m.index_select(0, row)
            output = op(x, history[0], matrix[0])
            h.index_copy_(0, row, history)
            m.index_copy_(0, row, matrix)
            return output
        mask = torch.arange(packet.numel()-4, device=packet.device)[None] <= packet[1:2]
        return self._forward(packet[:1], packet[2:3], packet[4:], cache, packet[1:2], apply, mask).argmax().view(1)

    def visual_chunk(self, key, hidden, positions, slots, past, cache, state):
        return self._forward(None, slots, past, cache, positions,
            lambda i, op, y: state.update(key, len(past), i, op, y), hidden=hidden)

    def _forward(self, tokens, slots, past, cache, pos, recur, mask=None, all_logits=False, hidden=None, return_hidden=False):
        x = F.embedding(tokens, self.embed) if hidden is None else hidden
        if pos.ndim == 2:
            phases = pos[..., None]*self.inv_freq
            angles = phases[:, 0].clone()
            for axis in (1, 2):
                columns = slice(axis, self.sections[axis]*3, 3)
                angles[:, columns] = phases[:, axis, columns]
        else:
            angles = pos[:, None]*self.inv_freq
        angles = angles.repeat(1, 2)[:, None]
        rope = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        for i, (op, before, after, gate, up, down) in enumerate(self.layers):
            y = _norm(x, before, self.eps)
            update = recur(i,op,y) if isinstance(op,GatedDelta) else op(y,rope,slots,past,cache,mask)
            x = x + (self.collective.all_reduce(update) if self.collective else update)
            y = _norm(x, after, self.eps)
            update = F.linear(F.silu(F.linear(y, gate)) * F.linear(y, up), down)
            x = x + (self.collective.all_reduce(update) if self.collective else update)
        if return_hidden:
            return x
        return F.linear(_norm(x if all_logits else x[-1], self.final, self.eps), self.head)
