"""Static layout of one replica and request-local KV slot ownership.

Ranks are relative to a single worker group. DP replicas never share slots,
dummy pages, relay indices or scheduler state.
"""
from dataclasses import dataclass

from .topology import ParallelTopology
from ember.execution.decode_buckets import DecodeBuckets

from ember.scheduling.scheduler import DeviceToken, StepPlan, TokenTask


@dataclass(frozen=True)
class GroupLayout:
    width: int
    attention_tp: int
    attention_dp: int
    expert_parallel: int
    ffn: str
    kv: str
    max_batch: int
    decode_rows: int

    @classmethod
    def resolve(cls, config, model_type):
        topology = ParallelTopology.from_config(config, model_type=model_type)
        width = topology.group_size
        from ember.models.adapter import has_experts
        experts = has_experts(config,model_type)
        local = config.ep_attention_dp
        return cls(width, topology.tp, width//topology.tp if local else 1, topology.ep or 1,
                   'expert' if experts else ('tensor' if width > 1 else 'local'),
                   'owner' if local else 'shared', config.max_batch,
                   config.ep_local_batch if local else config.max_batch)

    @property
    def private_rows(self):
        return self.decode_rows if self.kv == 'owner' else 0

    @property
    def relay_capacity(self):
        return self.attention_dp * self.decode_rows


class RequestSlots:
    """Keep row ownership stable across prompt ingestion, decode and relay."""
    def __init__(self, layout, num_blocks, block_size, decode_plan=None):
        self.width = layout.attention_dp
        self.replicas = layout.attention_tp
        self.stride = layout.decode_rows
        self.bucket_rows = (decode_plan or DecodeBuckets.resolve(self.stride)).lookup
        self.capacity = layout.relay_capacity
        self.owners = {}
        self.parts = tuple(slice(rank, None, self.width) for rank in range(self.width))
        self.order = tuple(rank * self.stride + row for row in range(self.stride)
                           for rank in range(self.width))
        # One reserved page per idle row. It never aliases a scheduler block.
        first = num_blocks - self.stride
        self.dummies = tuple(
            TokenTask(f'__ep_idle_{row}__', 0, 0, block * block_size,
                      (block * block_size,), 1, False, (block,))
            for row, block in enumerate(range(first, num_blocks)))

    def assign_prefill(self, chunks, pending):
        # The symmetric gather requires equal row counts. No prefix can be
        # borrowed from another rank and no occupied slot may change owner.
        if self.owners or pending is not None or not chunks or len(chunks) % self.width:
            return False
        length = len(chunks[0].token_ids)
        if not all(c.sample and c.start == 0 and len(c.token_ids) == length for c in chunks):
            return False
        for i, chunk in enumerate(chunks):
            self.owners[chunk.request_id] = self.order[i]
        return True

    def can_mix(self, plan, pending):
        # Ordinary mixed forwards read a replicated prefix and host token.
        return (bool(plan.tasks) and pending is None and
                all(t.sample and t.request_id not in self.owners and not isinstance(t.token_id, DeviceToken)
                    for t in plan.tasks))

    def split_decode(self, plan):
        owners = self.owners
        free = None
        last = 0
        for task in plan.tasks:
            key = task.request_id
            if key not in owners:
                if free is None:
                    occupied = set(owners.values())
                    free = (slot for slot in self.order if slot not in occupied)
                owners[key] = next(free)
            last = max(last, owners[key] % self.stride)
        rows = self.bucket_rows[last + 1]
        local = [list(self.dummies[:rows]) for _ in self.parts]
        for task in plan.tasks:
            rank, row = divmod(owners[task.request_id], self.stride)
            local[rank][row] = task
        from itertools import chain, repeat
        return chain.from_iterable(repeat(StepPlan(tuple(tasks),plan.copies),self.replicas)
                                   for tasks in local)
