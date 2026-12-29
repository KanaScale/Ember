"""Stream-private bindings for dense image instructions outside graph replay."""
from types import SimpleNamespace

import torch

from ember.models.dense import DenseForCausalLM
from ember.models.tp_fastpath import VocabEmbedding, VocabHead, VocabParallelModel, add_norm
from .image import FORMAT


class Embedding(SimpleNamespace):
    __call__ = VocabEmbedding.forward


class Head(SimpleNamespace):
    __call__ = VocabHead.forward
    greedy = VocabHead.greedy


class BoundImage:
    """Bind the packed tensor root once. Each stream gets its own output addresses."""
    __call__ = DenseForCausalLM.forward
    prefill_chunk = DenseForCausalLM.prefill_chunk
    prefill_batch = DenseForCausalLM.prefill_batch
    _project = VocabParallelModel._project
    output_contract = VocabParallelModel.output_contract
    from_image = True
    greedy_output = True

    def __init__(self, image, layout, operators=None, *, operator_config=None):
        from ember.models.prepared_norm import PreparedNorm
        self.config, self.program = image.config, image.program
        self.operators = operators
        self.weight_layout = layout
        self.weights = layout.tensors()
        self.prefill_prepare_contract = image.contracts['prefill_qkv_prepare']
        self.prefill_kv_only = self.program['kv_only']
        if operator_config is not None:
            from .vllm_ops import DenseOperators
            self.dense_ops = DenseOperators(operator_config, self.config, 'cuda')
            self.prepared_norm = self.dense_ops
        else:
            self.prepared_norm = PreparedNorm('cuda', exact_cute=True)
        self.first_norm = SimpleNamespace(prepared=self.prepared_norm)

    def bind(self, collective, tensors):
        self.model = Stack(self, collective, tensors)
        weight = self.weights[self.program['head']]
        self.lm_head = Head(weight=weight, out_features=weight.shape[0],
                            vocab_size=self.config.vocab_size, collective=collective)
        if self.operators is not None:
            self.lm_head.selection = self.operators
        return self

    def private_prefill(self, overlap):
        from copy import copy
        return copy(self).bind(overlap.collective, overlap.tensors)

    def report(self):
        return dict(format=FORMAT, blocks=len(self.program['blocks']), weights=len(self.weights),
                    parameters=sum(isinstance(w, torch.nn.Parameter) for w in self.weights.values()),
                    views_seconds=self.weight_layout.views_end - self.weight_layout.views_begin)


class Stack:
    """Resolve references once. No name lookups or module dispatch per block."""

    def __init__(self, image, collective, tensors):
        p, w, c = image.program, image.weights, image.config
        if hasattr(image, 'dense_ops'):
            self.prepare = image.dense_ops.prepare
            self.activate = image.dense_ops.activate
        else:
            from flashinfer.activation import silu_and_mul
            self.activate = silu_and_mul
            if image.operators is None:
                from ember.models.prefill_prepare import prepare_prefill
                self.prepare = prepare_prefill
            else:
                self.prepare = image.operators.prepare
        self.collective = collective
        self.geometry = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps, c.rope_theta)
        table = w[p['embedding']]
        self.embed_tokens = Embedding(weight=table, collective=collective, start=p['start'],
                                      num_embeddings=table.shape[0])
        self.first = image.first_norm
        self.input_buffer = tensors[p['input_buffer']]

        def norm(weight):
            return SimpleNamespace(weight=weight, eps=c.rms_norm_eps, prepared=image.prepared_norm)

        self.final = norm(w[p['final_norm']])
        self.blocks = []
        for block in p['blocks']:
            pre, qkv, q, k, out, post, gate, down = (w[name] for name in block['weights'])
            buffers = tuple(tensors[name] for name in block['outputs'])
            self.blocks.append((norm(pre), qkv.t(), q, k, out, norm(post), gate.t(), down, *buffers))

    def __call__(self, ids, positions, slots, context_slots, context_lengths, cache, decode_attention=None):
        fusion = self.collective.reduce_norm
        if fusion is not None:
            with self.collective.reduce_norm_scope():
                return self._run(ids, positions, slots, cache, decode_attention, fusion.add, False)
        return self._run(ids, positions, slots, cache, decode_attention, add_norm, False)

    def prefill_chunk(self, ids, slots, past_slots, cache, prefill_attention=None, positions=None, *, kv_only=False):
        if positions is None:
            start = past_slots.numel()
            positions = torch.arange(start, start + len(ids), device=ids.device)
        return self._run(ids, positions, slots, cache, prefill_attention, add_norm, kv_only)

    def _run(self, ids, positions, slots, cache, attention, normalize, kv_only, *, segments=None):
        if segments is None:
            blocks = enumerate(self.blocks)
        else:
            blocks = segments(self.blocks)
        rows = ids.shape[0]
        residual = self.embed_tokens(ids)
        value = self.input_buffer[:rows]
        first = self.blocks[0][0]
        self.first.prepared.run(value, residual, first.weight, first.eps)
        silu_and_mul = self.activate
        mm, reduce = torch.mm, self.collective.linear_reduce
        if (routing := getattr(self, 'lora_rows', None)) is not None:
            mm = routing.mm
            reduce = lambda x,w: routing.reduce(self.collective,x,w)
        last = len(self.blocks) - 1
        for i, (pre, packed, q, k, out, post, gate, down, qkv, attn, up, active) in blocks:
            if i:
                value, residual = normalize(value, residual, pre, True)
            z = mm(value, packed, out=qkv[:rows])
            stop = kv_only and i == last
            query = self.prepare(z, q, k, positions, slots, cache.key[i], cache.value[i],
                                 *self.geometry, kv_only=stop)
            if stop:
                return None
            context = attention.run(query, cache.paged(i), out=attn[:rows].view(query.shape))
            value = reduce(context.reshape(rows, -1), out)
            value, residual = normalize(value, residual, post, True)
            gate_up = mm(value, gate, out=up[:rows])
            activated = active[:rows]
            silu_and_mul(gate_up, out=activated)
            value = reduce(activated, down)
        return normalize(value, residual, self.final, True)[0]
