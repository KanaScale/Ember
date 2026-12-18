"""Spend schema-proven scratch savings on KV before any graph is created."""
from dataclasses import asdict, dataclass

from ember.resources.resource_plan import compile_plan


@dataclass(frozen=True)
class KVCapacityPlan:
    base_blocks: int
    blocks: int
    bytes_per_block: int
    demand_blocks: int
    reclaimed_bytes: int
    invested_bytes: int
    workspace_digest: str
    automatic: bool
    virtual_capacity: bool = False

    def description(self):
        result = {'version': 2 if self.virtual_capacity else 1, **asdict(self)}
        if not self.virtual_capacity:
            result.pop('virtual_capacity')
        return result


def plan_kv_capacity(workspace, kv_resources, *, base_blocks, max_batch, max_context,
                     block_size, automatic=False, virtual_capacity=False):
    # Recompile the same resource declarations without optional scratch sharing.
    # Declared aliases remain aliases, so they cannot create fictitious savings.
    dedicated = compile_plan(workspace.resources, workspace.operations)
    reclaimed = dedicated.storage_bytes - workspace.storage_bytes
    kv_bytes = compile_plan(kv_resources).storage_bytes
    bytes_per_block = kv_bytes // base_blocks
    demand = 1 + max_batch * ((max_context + block_size - 1) // block_size)
    extra = min(reclaimed // bytes_per_block, max(0, demand - base_blocks)) if automatic else 0
    blocks = max(base_blocks + extra, demand) if virtual_capacity else base_blocks + extra
    return KVCapacityPlan(base_blocks, blocks, bytes_per_block, demand,
                          reclaimed, extra * bytes_per_block, workspace.digest, automatic,
                          virtual_capacity)


def physical_kv_budget(plans, snapshots, device_budget_bytes, *, fixed_groups=0):
    """Bind a common slab limit after all ranks finish preparing their resources."""
    group_bytes = plans[0]['group_bytes']
    limits = [min(device_budget_bytes, s['total_bytes']) -
              (s['device_used_bytes'] - s['kv_resident_bytes']) for s in snapshots]
    groups = min(plans[0]['virtual_bytes'] // group_bytes,
                 min(limits) // group_bytes)
    if fixed_groups:
        if not 1 <= fixed_groups <= groups:
            raise ValueError(f'fixed KV group count {fixed_groups} exceeds available capacity {groups}')
        groups = fixed_groups
    if groups < 1:
        raise ValueError('device memory budget cannot hold prepared resources and pinned KV')
    return {'version': 1, 'device_budget_bytes': device_budget_bytes,
            'kv_group_limit': groups, 'kv_budget_bytes': groups * group_bytes,
            'rank_non_kv_bytes': [s['device_used_bytes'] - s['kv_resident_bytes'] for s in snapshots],
            'completion_domain': 'serial-worker'}


def capped_kv_budget(ceiling,mib):
    """Apply a runtime cap to the smallest rank's prepared capacity."""
    if mib is None:
        return ceiling
    size = ceiling['kv_budget_bytes']//ceiling['kv_group_limit']
    if type(mib) is not int or mib*1024**2<size:
        raise ValueError('KV cap cannot hold the pinned mapping group')
    groups = min(ceiling['kv_group_limit'],mib*1024**2//size)
    return dict(ceiling,kv_group_limit=groups,kv_budget_bytes=groups*size)


def agreed_kv_capacity(ranks):
    """One initialization boundary: all rank allocations must match scheduling."""
    capacity = ranks[0]['kv_capacity']
    if any(rank['kv_capacity'] != capacity for rank in ranks[1:]):
        raise ValueError('rank KV capacity plans differ')
    return capacity['blocks']
