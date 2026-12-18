"""Optional per-request recurrent state. Metadata is safe in the control process."""
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class RecurrentPlan:
    layers: tuple[int, ...]
    slots: int
    checkpoints: int
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    kernel: int
    dtype: str

    def __post_init__(self):
        if not self.layers or tuple(sorted(set(self.layers))) != self.layers or self.layers[0] < 0:
            raise ValueError('expected ordered recurrent layer ids')
        if (min(self.slots, self.key_heads, self.value_heads, self.key_dim, self.value_dim) <= 0
                or self.checkpoints < 0 or self.kernel < 2 or self.value_heads % self.key_heads
                or self.dtype not in ('float32', 'float16', 'bfloat16')):
            raise ValueError('invalid recurrent state layout')

    @classmethod
    def from_config(cls, config, slots, checkpoints=0, *, tp=1, dtype='bfloat16'):
        k, v = config['linear_num_key_heads'], config['linear_num_value_heads']
        if tp < 1 or k % tp or v % tp:
            raise ValueError('recurrent heads cannot be sharded evenly')
        layers = tuple(i for i, t in enumerate(config['layer_types']) if t == 'linear_attention')
        return cls(layers, slots, checkpoints, k//tp, v//tp, config['linear_key_head_dim'],
                   config['linear_value_head_dim'], config['linear_conv_kernel_dim'], dtype)

    @property
    def channels(self):
        return 2*self.key_heads*self.key_dim + self.value_heads*self.value_dim

    def description(self):
        n = self.slots + self.checkpoints
        return dict(version=1, **{**vars(self), 'layers': list(self.layers)},
                    history=[n, len(self.layers), self.channels, self.kernel-1],
                    matrix=[n, len(self.layers), self.value_heads, self.key_dim, self.value_dim],
                    matrix_dtype='float32', commit='all-layers', resume='exact-prefix')

    @classmethod
    def restore(cls, record):
        args = {k: record[k] for k in cls.__annotations__}
        args['layers'] = tuple(args['layers'])
        plan = cls(**args)
        if plan.description() != record:
            raise ValueError('incompatible recurrent state layout')
        return plan


class RecurrentState:
    """Fixed storage per rank. Live requests and prefix snapshots never alias."""
    def __init__(self, plan, device):
        import torch
        self._init_slots(plan)
        spec = plan.description()
        self.history = torch.empty(spec['history'], device=device, dtype=getattr(torch, plan.dtype))
        self.matrix = torch.empty(spec['matrix'], device=device, dtype=torch.float32)

    def _init_slots(self,plan):
        self.plan = plan
        self.free = list(reversed(range(plan.slots)))
        self.live = {}
        self.saved = OrderedDict()
        self.position = {}
        self.pending = {}

    def register_resources(self, resources):
        resources.contract('recurrent', self.plan.description())
        resources.tensor('recurrent:history', self.history, owner='recurrent')
        resources.tensor('recurrent:matrix', self.matrix, owner='recurrent')

    def _copy(self, dest, src):
        self.history[dest].copy_(self.history[src])
        self.matrix[dest].copy_(self.matrix[src])

    def acquire(self, key, prefix=()):
        if key in self.live or not self.free:
            raise ValueError('duplicate request or no free state slot')
        if prefix and prefix not in self.saved:
            raise ValueError('no exact recurrent checkpoint')
        self.live[key] = self.free.pop()
        self.resume(key, prefix)

    def resume(self, key, prefix):
        if key in self.pending:
            raise ValueError('unfinished recurrent update')
        slot = self.live[key]
        if prefix:
            if prefix not in self.saved:
                raise ValueError('no exact recurrent checkpoint')
            self._copy(slot, self.saved[prefix])
            self.saved.move_to_end(prefix)
        else:
            self._zero(slot)
        self.position[key] = len(prefix)

    def _zero(self,slot):
        self.history[slot].zero_()
        self.matrix[slot].zero_()

    def release(self, key):
        self.free.append(self.live.pop(key))
        self.pending.pop(key, None)
        del self.position[key]

    def checkpoint(self, key, prefix):
        if key in self.pending or not prefix or self.position[key] != len(prefix):
            raise ValueError('checkpoint must follow a complete step')
        if not self.plan.checkpoints:
            return
        if prefix in self.saved:
            self.saved.move_to_end(prefix)
            return
        if len(self.saved) == self.plan.checkpoints:
            _, slot = self.saved.popitem(last=False)
        else:
            slot = self.plan.slots + len(self.saved)
        self._copy(slot, self.live[key])
        self.saved[prefix] = slot

    def update(self, key, start, layer, op, hidden):
        """Run one layer on [tokens,hidden]. A failed step requires release."""
        end = start + hidden.size(0)
        i, expected = self.pending.get(key, (0, end))
        if (end <= start or self.position[key] != start or expected != end
                or i < 0 or self.plan.layers[i] != layer):
            raise ValueError('out-of-order recurrent state update')
        slot = self.live[key]
        self.pending[key] = (-1, end)
        result = op(hidden, self.history[slot, i], self.matrix[slot, i])
        if i+1 == len(self.plan.layers):
            del self.pending[key]
            self.position[key] = end
        else:
            self.pending[key] = (i+1, end)
        return result
