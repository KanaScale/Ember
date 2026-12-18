"""Parallel axes and device placement shared by CLI, replicas and workers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelTopology:
    dp: int
    tp: int
    ep: int | None = None  # Unspecified until the checkpoint type is known.

    def __post_init__(self):
        if self.dp < 1:
            raise ValueError('--dp-size must be positive')
        if self.tp not in (1, 2, 4) or self.ep not in (None, 1, 2, 4):
            raise ValueError('Worker groups support widths of 1, 2 or 4')
        if self.ep is not None and self.ep % self.tp:
            raise ValueError('attention TP must divide the expert group')

    @classmethod
    def from_config(cls, config, dp=1, model_type=None):
        tp = config.attention_tp_size or config.world_size
        from ember.models.adapter import has_experts
        ep = config.world_size if tp != config.world_size or has_experts(config,model_type) else None
        return cls(dp, tp, ep)

    @property
    def group_size(self):
        # Attention partitions are contiguous within a replica.
        return self.ep or self.tp

    @property
    def pure_ep(self):
        return self.tp == 1 and self.group_size > 1

    @property
    def total_gpus(self):
        return self.dp * self.group_size

    def partition(self, values):
        return tuple(values[i:i + self.group_size]
                     for i in range(0, self.total_gpus, self.group_size))

    def device_groups(self, visible, devices=None):
        devices = tuple(devices) if devices is not None else tuple(visible[:self.total_gpus])
        if (len(devices) != self.total_gpus or len(set(devices)) != self.total_gpus
                or any(not device or device not in visible for device in devices)):
            raise ValueError('Worker groups require distinct allocated visible GPUs in CUDA_VISIBLE_DEVICES')
        return self.partition(devices)

    def cpu_plans(self, groups):
        from .worker_affinity import plan_worker_cpus
        plan = plan_worker_cpus(tuple(device for group in groups for device in group))
        cpus = self.partition(plan['rank_cpus'])
        nodes = self.partition(plan['gpu_numa_nodes'])
        return tuple({**plan, 'rank_cpus': cpu, 'gpu_numa_nodes': node}
                     for cpu, node in zip(cpus, nodes))
