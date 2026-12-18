"""Native expert sharding with fixed-shape routing for graph capture.

Attention and router inputs are replicated after their TP reductions. Every
rank owns a disjoint expert interval; their weighted partial outputs sum to
the reference MoE output. Fixed-shape batches avoid dynamic all-to-all counts
and keep the existing TP collective and graph lifecycle.
"""
import os
import torch
from torch import nn
from torch.nn import functional as F


class ExpertParallelMLP(nn.Module):
    def __init__(self, config, collective, *, fused_moe=False, attention_dp=False, expert_options=None):
        from ember.execution.planning import ExpertOptions
        expert_options = expert_options or ExpertOptions.resolve(attention_dp, fused_moe)
        super().__init__()
        if config.num_experts % collective.world_size:
            raise ValueError('num_experts must be divisible by EP size')
        self.collective = collective
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.expert_start = collective.rank * (config.num_experts // collective.world_size)
        self.expert_count = config.num_experts // collective.world_size
        if fused_moe and (config.moe_intermediate_size % 32 or config.hidden_size % 8):
            raise ValueError('fused EP requires expert width divisible by 32 and hidden width by 8')
        self.fused_moe = fused_moe
        self.attention_dp = attention_dp
        self.attention_owner = getattr(collective,'attention_owner',collective.rank)
        # SAVE captures this qualified decode tactic; LOAD replays its kernels.
        # Prefill keeps its independent, unchanged tactic selection.
        self.decode_tactic = None
        if (fused_moe and attention_dp and
                (collective.world_size, config.hidden_size, config.moe_intermediate_size,
                 self.num_experts, self.top_k) == (4, 2048, 768, 128, 8)):
            self.decode_tactic = (64, ((64, 64), 1), ((64, 64), (1, 1), False))
        self.small_decode = self.decode_tactic is not None and expert_options.small_decode
        self.eager_prefill = fused_moe and os.environ.get('EMBER_EP_EAGER_PREFILL') == '1'
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.Module()
        gate_up_shape = ((self.expert_count, config.moe_intermediate_size // 32, 2,
                          32, config.hidden_size) if fused_moe else
                         (self.expert_count, 2 * config.moe_intermediate_size, config.hidden_size))
        self.experts.register_parameter('gate_up_proj', nn.Parameter(torch.empty(gate_up_shape)))
        self.experts.register_parameter('down_proj', nn.Parameter(torch.empty(
            self.expert_count, config.hidden_size, config.moe_intermediate_size)))

    def forward(self, x, *, tactic=None, local_prefill=False):
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])
        if local_prefill:
            tokens = self.collective.gather_expert_input(tokens)
        if tactic is not None and self.norm_topk_prob:
            from .moe_route import route_top8
            scores, experts = route_top8(self.gate(tokens), from_logits=True)
        else:
            probs = F.softmax(self.gate(tokens).float(), dim=-1)
            scores, experts = probs.topk(self.top_k, dim=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(dim=-1, keepdim=True)
        if self.fused_moe:
            if tactic is not None and self.small_decode and tokens.shape[0] == 4:
                from .small_moe import small_experts
                output = small_experts(tokens, experts, scores,
                    self.experts.gate_up_proj, self.experts.down_proj, self.expert_start)
                return self.collective.all_reduce(output).reshape(shape)
            from flashinfer import cute_dsl_fused_moe_bf16
            output = cute_dsl_fused_moe_bf16(
                tokens, experts.to(torch.int32), scores,
                self.experts.gate_up_proj.view(self.expert_count, -1, shape[-1]),
                self.experts.down_proj, num_experts=self.num_experts, top_k=self.top_k,
                num_local_experts=self.expert_count, local_expert_offset=self.expert_start,
                use_fused_finalize=False, tactic=tactic)
            if local_prefill:
                return self.collective.scatter_prefill(output).reshape(shape)
            return self.collective.all_reduce(output).reshape(shape)
        local = experts - self.expert_start
        weights = (scores * ((local >= 0) & (local < self.expert_count))).to(tokens.dtype)
        local = local.clamp(0, self.expert_count - 1).reshape(-1)
        routed = tokens.repeat_interleave(self.top_k, dim=0)
        # Limit gather storage independently of the prefill batch. The chunk
        # boundary depends only on tensor shape, so SAVE/LOAD capture is stable.
        partial = []
        for offset in range(0, local.numel(), 16):
            indices = local[offset:offset + 16]
            values = routed[offset:offset + 16].unsqueeze(-1)
            gate_up = torch.bmm(self.experts.gate_up_proj.index_select(0, indices), values).squeeze(-1)
            gate, up = gate_up.chunk(2, dim=-1)
            activated = (F.silu(gate) * up).unsqueeze(-1)
            output = torch.bmm(self.experts.down_proj.index_select(0, indices), activated).squeeze(-1)
            partial.append(output)
        output = torch.cat(partial, dim=0).reshape(-1, self.top_k, shape[-1])
        output = (output * weights.unsqueeze(-1)).sum(dim=1)
        return self.collective.all_reduce(output).reshape(shape)

    def forward_decode(self, x):
        rows = x.reshape(-1, x.shape[-1])
        if getattr(self.collective, 'ep_one_shot', False):
            gathered = self.collective.gather_expert_input(rows)
        else:
            gathered = self.collective.all_gather(rows).flatten(0, 1)
        complete = self.forward(gathered, tactic=self.decode_tactic)
        return complete.reshape(-1, *x.shape)[self.attention_owner]

    def forward_prefill(self, x):
        """Use the BF16 expert path for prefill without CuTe's LOAD-time JIT."""
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])
        probs = F.softmax(self.gate(tokens).float(), dim=-1)
        scores, experts = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(dim=-1, keepdim=True)
        local = experts - self.expert_start
        weights = (scores * ((local >= 0) & (local < self.expert_count))).to(tokens.dtype)
        local = local.clamp(0, self.expert_count - 1).reshape(-1)
        routed = tokens.repeat_interleave(self.top_k, dim=0)
        bank = self.experts.gate_up_proj
        width = self.experts.down_proj.shape[-1]
        partial = []
        for offset in range(0, local.numel(), 16):
            indices = local[offset:offset + 16]
            selected = bank.index_select(0, indices).view(
                indices.numel(), width // 32, 2, 32, shape[-1])
            gate = selected[:, :, 1].reshape(indices.numel(), width, shape[-1])
            up = selected[:, :, 0].reshape(indices.numel(), width, shape[-1])
            gate_up = torch.bmm(torch.cat((gate, up), dim=1),
                                routed[offset:offset + 16].unsqueeze(-1)).squeeze(-1)
            gate, up = gate_up.chunk(2, dim=-1)
            activated = (F.silu(gate) * up).unsqueeze(-1)
            partial.append(torch.bmm(self.experts.down_proj.index_select(0, indices),
                                     activated).squeeze(-1))
        output = torch.cat(partial, dim=0).reshape(-1, self.top_k, shape[-1])
        output = (output * weights.unsqueeze(-1)).sum(dim=1)
        return self.collective.all_reduce(output).reshape(shape)
