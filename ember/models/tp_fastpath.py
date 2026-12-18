"""Packed TP execution: deferred residuals and vocabulary-parallel weights.

The CPU path is the mathematical reference; CUDA BF16 uses FlashInfer add-norm.
All objects and shapes are selected before graph materialization.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .dense import Backbone, CheckpointEmbedding, DenseForCausalLM


def vocab_partition_width(vocab_size, world_size):
    # 16-byte aligned BF16 partitions for both multicast and sum-gather.
    return ((vocab_size + world_size * 8 - 1) // (world_size * 8)) * 8


def add_norm(value, residual, norm, fused, *, round_residual=False):
    if round_residual and fused:
        from .residual_norm import add_rmsnorm_bf16_residual
        add_rmsnorm_bf16_residual(value, residual, norm.weight, norm.eps)
        return value, residual
    if residual.dtype == torch.float32 and value.dtype != torch.float32:
        if fused:
            from .residual_norm import add_rmsnorm_fp32_residual
            add_rmsnorm_fp32_residual(value, residual, norm.weight, norm.eps)
            return value, residual
        residual = residual + value.float()
        normalized = residual * torch.rsqrt(residual.square().mean(-1, keepdim=True) + norm.eps)
        return (normalized * norm.weight.float()).to(value.dtype), residual
    if fused:
        norm.prepared.add(value, residual, norm.weight, norm.eps)
        return value, residual
    residual = residual + value
    return norm(residual), residual


class ResidualBackbone(Backbone):
    """Keep the MLP contribution separate until the next layer's input norm."""
    def __init__(self, config):
        super().__init__(config)
        self.residual_in_fp32 = config.residual_in_fp32

    def _run(self, token_ids, method, arguments, *, kv_only=False, reduce_norm=None, ep_local=False):
        normalize = reduce_norm.add if reduce_norm is not None else add_norm
        if getattr(self, 'round_residual', False):
            from functools import partial
            normalize = partial(add_norm, round_residual=True)
        value = self.embed_tokens(token_ids)
        residual = None
        for index, layer in enumerate(self.layers):
            if residual is None:
                residual = (value.float() if self.residual_in_fp32 and
                            value.dtype in (torch.bfloat16, torch.float16) else value)
                value = layer.input_layernorm(value)
            else:
                value, residual = normalize(value, residual, layer.input_layernorm, self.fused)
            if kv_only and index==len(self.layers)-1:
                layer.self_attn.prefill_kv(value,index,*arguments)
                return None
            value = getattr(layer.self_attn, method)(value, index, *arguments)
            value, residual = normalize(value, residual, layer.post_attention_layernorm, self.fused)
            if method == 'forward' and getattr(layer.mlp, 'attention_dp', False):
                value = layer.mlp.forward_decode(value)
            elif ep_local and getattr(layer.mlp, 'attention_dp', False):
                value = layer.mlp(value, local_prefill=True)
            elif method != 'forward' and getattr(layer.mlp, 'eager_prefill', False):
                value = layer.mlp.forward_prefill(value)
            else:
                value = layer.mlp(value)
        value, _ = normalize(value, residual, self.norm, self.fused)
        return value

    def forward(self, token_ids, positions, write_slots, context_slots, context_lengths, cache,
                decode_attention=None):
        collective = getattr(self.embed_tokens, 'collective', None)
        if getattr(collective, 'reduce_norm', None) is not None:
            with collective.reduce_norm_scope():
                return self._run(token_ids, 'forward',
                    (positions, write_slots, context_slots, context_lengths, cache, decode_attention),
                    reduce_norm=collective.reduce_norm)
        return self._run(token_ids, 'forward',
                         (positions, write_slots, context_slots, context_lengths, cache, decode_attention))

    def prefill(self, token_ids, slots, cache):
        positions = torch.arange(len(token_ids), device=token_ids.device)
        return self._run(token_ids, 'prefill', (positions, slots, cache))

    def prefill_chunk(self, token_ids, slots, past_slots, cache, prefill_attention=None, positions=None,
                      *, kv_only=False, ep_local=False):
        start = past_slots.numel()
        if positions is None:
            positions = torch.arange(start, start + len(token_ids), device=token_ids.device)
        return self._run(token_ids, 'prefill_chunk',
                         (positions, slots, past_slots, cache, prefill_attention),kv_only=kv_only, ep_local=ep_local)


class VocabEmbedding(CheckpointEmbedding):
    def forward(self, ids):
        local = ids - self.start
        valid = (local >= 0) & (local < self.num_embeddings)
        output = F.embedding(local.clamp(0, self.num_embeddings - 1), self.weight)
        output = output * valid.unsqueeze(-1)
        return self.collective.all_reduce(output)


class VocabHead(nn.Linear):
    def forward(self, hidden):
        local = F.linear(hidden, self.weight)
        # Gather rows in rank order, then restore [..., vocab] layout.
        gathered = self.collective.full_logits(local.reshape(-1, self.out_features))
        full = gathered.movedim(0, -2).reshape(*hidden.shape[:-1], -1)
        return full[..., :self.vocab_size].contiguous()

    def greedy(self, hidden, *, bucket_candidates=False, scores=None):
        from ember.execution import greedy_output
        ops = getattr(self, 'selection', greedy_output)
        if scores is None:
            local = F.linear(hidden, self.weight)
        else:
            rows = hidden.reshape(-1,hidden.shape[-1])
            local = torch.mm(rows,self.weight.t(),out=scores[:rows.shape[0]])
        candidate = ops.local_candidate(local, self.collective.rank * self.out_features, self.vocab_size)
        rows = candidate.shape[0]
        if bucket_candidates:
            # Only the four-float candidate packet is padded. Reuse the row
            # specializations already prepared by the persisted decode buckets;
            # arbitrary mixed sample counts must not JIT in the request path.
            bucket = 1 << (rows - 1).bit_length()
            if bucket != rows:
                candidate = F.pad(candidate, (0, 0, 0, bucket - rows))
        gathered = self.collective.all_gather(candidate)
        return ops.select_candidates(gathered)[:rows].view(hidden.shape[:-1])


class VocabParallelModel(DenseForCausalLM):
    greedy_output = True

    def _project(self, hidden, greedy, *, bucket_candidates=False):
        return self.lm_head.greedy(hidden, bucket_candidates=bucket_candidates) if greedy else self.lm_head(hidden)

    def output_contract(self):
        from ember.execution.greedy_output import output_contract
        head = self.lm_head
        return output_contract(head.vocab_size, head.out_features, head.collective.world_size)

    def __init__(self, config, collective, fused, *, backbone_type=ResidualBackbone):
        nn.Module.__init__(self)
        self.config = config
        self.model = backbone_type(config)
        self.model.fused = fused
        width = vocab_partition_width(config.vocab_size, collective.world_size)
        embedding = VocabEmbedding(width, config.hidden_size)
        embedding.start = collective.rank * width
        embedding.collective = collective
        head = VocabHead(config.hidden_size, width, bias=False)
        head.vocab_size = config.vocab_size
        head.collective = collective
        self.model.embed_tokens = embedding
        self.lm_head = head
        if config.tie_word_embeddings:
            head.weight = embedding.weight


class EPVocabParallelModel(VocabParallelModel):
    """Request-local decode backbone, replicated embedding and TP vocabulary head."""
    ep_vocab_shard = True

    def __init__(self, config, collective, *, backbone_type=Backbone):
        if config.tie_word_embeddings:
            raise ValueError('EP vocabulary sharding requires an untied LM head')
        DenseForCausalLM.__init__(self, config, backbone_type=backbone_type)
        width = vocab_partition_width(config.vocab_size, collective.world_size)
        self.lm_head = VocabHead(config.hidden_size, width, bias=False)
        self.lm_head.vocab_size = config.vocab_size
        self.lm_head.collective = collective

    def output_contract(self):
        return {**super().output_contract(), 'embedding': 'replicated',
                'decode_hidden': 'rank-major-all-gather', 'prefill_hidden': 'replicated'}

    def forward(self, token_ids, positions, write_slots, context_slots, context_lengths,
                cache, decode_attention=None, *, greedy=False):
        hidden = self.model(token_ids, positions, write_slots, context_slots,
                            context_lengths, cache, decode_attention)
        return self._project_local(hidden, greedy)

    def prefill_local(self, tokens, positions, slots, cache, attention, rows):
        hidden = self.model.prefill_chunk(tokens, slots, slots[:0], cache, attention,
                                          positions=positions, ep_local=True)
        return self._project_local(hidden.index_select(0, rows), True)

    def _project_local(self, hidden, greedy):
        collective = self.lm_head.collective
        batch = hidden.shape[0]
        gathered = collective.all_gather(hidden).flatten(0, 1)
        output = self._project(gathered, greedy)
        return output.narrow(0, collective.rank * batch, batch)
