"""Resolve runtime scheduling once, before the coordinator or workers serve requests.

Rules describe independent decisions. Captured shapes, operator qualifications
and transport layouts live outside the runtime policy and have a different
archive lifetime.
"""
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from ember.distributed.config import ParallelConfig


@dataclass(frozen=True)
class Feature:
    name: str
    supported: Callable[['ParallelConfig'], bool]
    requested: Callable[['ParallelConfig'], bool]
    requirement: str
    explicit: bool = False


def owner_prefill(c):
    return c.capabilities.owner_prefill


def prepared_turnover(c):
    # Fixed and budgeted KV share the same prepared rows. Only physical
    # eviction candidates depend on a device memory budget.
    return c.capabilities.staged_rows and c.batch_token_budget > 0


def long_owner_prefill(c):
    return owner_prefill(c) and c.prefill_chunk_size >= 2048


def supports_mixed(c):
    if owner_prefill(c):
        return c.prefill_chunk_size > 0
    return (c.prefill_decode_overlap and c.prefill_token_relay
            and c.mixed_prefill_tokens <= c.prefill_capacity - c.max_batch)


def supports_streaming(c):
    return prepared_turnover(c) and c.mixed_forward


def streaming_limit(c):
    if c.streaming_prefill_tokens is not None:
        return c.streaming_prefill_tokens
    # Smaller batches already fit the cap, including their decode rows.
    return 512 if supports_streaming(c) and c.batch_token_budget > 512 else 0


def streaming_deadline(c):
    if c.streaming_ttft_ms is not None:
        return c.streaming_ttft_ms
    # A user-supplied limit alone keeps its original fixed-cap semantics.
    return 2000 if c.streaming_prefill_tokens is None and streaming_limit(c) else 0


# Auto features are selected only when eligible. Explicit requests must bind.
SCHEDULING_FEATURES = (
    Feature('streaming_prefill_tokens', supports_streaming, lambda c: streaming_limit(c) > 0,
            'prepared mixed forward without a dedicated backbone', explicit=True),
    Feature('streaming_ttft_ms', lambda c: streaming_limit(c) > 0, lambda c: streaming_deadline(c) > 0,
            'streaming_prefill_tokens', explicit=True),
    Feature('pack', lambda c: prepared_turnover(c) or long_owner_prefill(c),
            lambda c: c.optimize_turnover, 'prepared rows with token budget or long owner-local attention'),
    Feature('mixed_fa2', lambda c: prepared_turnover(c) and getattr(c, 'operator_backend', 'ember') == 'ember',
            lambda c: c.optimize_turnover and c.mixed_fa2_policy != 'auto', 'prepared FlashInfer mixed attention'),
    Feature('kv_leaf_candidates', lambda c: prepared_turnover(c) and c.capabilities.physical_kv,
            lambda c: c.optimize_turnover, 'physical KV budget'),
    Feature('mixed_forward', supports_mixed, lambda c: c.mixed_forward,
            'overlap, token relay and capacity for decode plus prefill or chunked EP', explicit=True),
    Feature('local_prefill', lambda c: owner_prefill(c) and c.coalesce_prefill and not c.activation_arena,
            lambda c: c.ep_prefill_dp, 'coalesced FlashInfer fused EP attention DP without activation arena', explicit=True),
)


@dataclass(frozen=True)
class SchedulePlan:
    graph_policy: str
    mixed_fa2: bool
    kv_leaf_candidates: bool
    local_prefill: bool
    mixed_forward: bool
    overlap: bool
    prefill_relay: bool
    decode_relay: bool
    owner_relay: bool
    chunk_size: int
    coalesce_tokens: int
    mixed_prefill_tokens: int
    batch_token_budget: int
    streaming_prefill_tokens: int
    streaming_ttft_ms: int
    streaming_step_ms: int
    recover_backlog: bool

    def iteration_options(self, max_batch):
        options = dict(token_budget=max_batch + self.chunk_size, chunk_size=self.chunk_size,
                       coalesce_tokens=self.coalesce_tokens, mixed_prefill_tokens=self.mixed_prefill_tokens,
                       batch_token_budget=self.batch_token_budget)
        if self.streaming_prefill_tokens:
            options['streaming_prefill_tokens'] = self.streaming_prefill_tokens
        return options


def schedule_report(c):
    plan = c.schedule
    report = {}
    for feature in SCHEDULING_FEATURES:
        active = plan.graph_policy == 'pack' if feature.name == 'pack' else getattr(plan, feature.name)
        reason = 'explicit graph schedule' if feature.name == 'pack' and c.graph_schedule else (
            'not requested' if not feature.requested(c) else feature.requirement)
        if not active and feature.requested(c) and not (feature.name == 'pack' and c.graph_schedule):
            reason = 'requires ' + reason
        report[feature.name] = {'enabled': bool(active), 'reason': reason}
    return report


def resolve_schedule(c):
    if c.recover_backlog and not streaming_deadline(c):
        raise ValueError('recover_backlog requires a streaming TTFT budget')
    selected = set()
    for feature in SCHEDULING_FEATURES:
        if not feature.requested(c):
            continue
        if feature.supported(c):
            selected.add(feature.name)
        elif feature.explicit:
            raise ValueError(f'{feature.name} requires {feature.requirement}')
    return SchedulePlan(
        graph_policy=c.graph_schedule or ('pack' if 'pack' in selected else ''),
        mixed_fa2='mixed_fa2' in selected, kv_leaf_candidates='kv_leaf_candidates' in selected,
        local_prefill='local_prefill' in selected, mixed_forward='mixed_forward' in selected,
        overlap=c.prefill_decode_overlap, prefill_relay=c.prefill_token_relay,
        decode_relay=c.decode_fastpath or c.ep_decode_relay, owner_relay=c.ep_decode_relay,
        chunk_size=c.prefill_chunk_size, coalesce_tokens=c.prefill_capacity if c.coalesce_prefill else 0,
        mixed_prefill_tokens=c.mixed_prefill_tokens, batch_token_budget=c.batch_token_budget,
        streaming_prefill_tokens=streaming_limit(c),
        streaming_ttft_ms=streaming_deadline(c), streaming_step_ms=c.streaming_step_ms,
        recover_backlog=c.recover_backlog)
