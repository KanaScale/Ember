"""Experiment-only hooks, loaded as sitecustomize; never used by production."""
import json
import os
from pathlib import Path

from ember.cache.kv_vmm import KVVirtualMemory, checked

_update, _zero, _report, _close = (KVVirtualMemory.update, KVVirtualMemory.zero,
                                  KVVirtualMemory.report, KVVirtualMemory.close)


def zero(self, groups=None):
    groups = tuple(self.mapped if groups is None else groups)
    self._experiment_zero_bytes = getattr(self, '_experiment_zero_bytes', 0) + len(groups) * self.plan.group_bytes
    self._experiment_zero_calls = getattr(self, '_experiment_zero_calls', 0) + len(groups)
    return _zero(self, groups)


def update(self, delta):
    _update(self, delta)
    if os.environ.get('KV_INIT_POISON') == '1':
        import torch
        for group in delta['commit']:
            if group:
                # BF16 0x7fff is NaN. Only lengths/writes may make these pages safe.
                checked(self.cuda.cuMemsetD16Async(self.addresses(group)[0], 0x7fff,
                    self.plan.group_bytes // 2, torch.cuda.current_stream().cuda_stream))
                self._experiment_poison_groups = getattr(self, '_experiment_poison_groups', 0) + 1


def report(self):
    return {**_report(self), 'initialization_bytes': getattr(self, '_experiment_zero_bytes', 0),
            'initialization_calls': getattr(self, '_experiment_zero_calls', 0),
            'poison_groups': getattr(self, '_experiment_poison_groups', 0)}


def close(self):
    import torch
    from collections import Counter
    snapshot = torch.cuda.memory_snapshot()
    states = Counter()
    for segment in snapshot:
        for block in segment['blocks']:
            states[block['state']] += block['size']
    free, total = torch.cuda.mem_get_info()
    out = Path(os.environ['KV_INIT_AUDIT'])
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{os.getpid()}.json').write_text(json.dumps({
        'kv': report(self), 'device_used_bytes': total-free,
        'torch_allocated_bytes': torch.cuda.memory_allocated(),
        'torch_reserved_bytes': torch.cuda.memory_reserved(),
        'allocator_block_states': dict(states),
        'segments': [{k: v for k, v in s.items() if k != 'blocks'} for s in snapshot]}, indent=2))
    _close(self)


KVVirtualMemory.update = update
KVVirtualMemory.zero = zero
KVVirtualMemory.report = report
KVVirtualMemory.close = close
