"""CPU-only identity shared by resource, function and collective providers.

This is a resource-lifetime contract, not proof of CUDA initialization. Providers
must attest actual materialization separately. Never persist local handles.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re


_HASH = re.compile(r'[0-9a-f]{64}')


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'missing {name}')


def require_hash(value, name):
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise ValueError(f'invalid {name}')


@lru_cache(maxsize=512, typed=True)
def _validate_scope(rank, world_size, group, generation, device, context, compatibility):
    """Cache only immutable descriptor values, never live resource validity."""
    if (type(rank) is not int or type(world_size) is not int
            or world_size < 1 or not 0 <= rank < world_size
            or type(device) is not int or device < 0):
        raise ValueError('invalid binding rank/device')
    for name, value in (('group', group), ('generation', generation),
                        ('context', context), ('compatibility', compatibility)):
        require_text(value, name)


@dataclass(frozen=True)
class BindingScope:
    rank: int
    world_size: int
    group: str
    generation: str
    device: int
    context: str
    compatibility: str

    def validate(self):
        values = (self.rank, self.world_size, self.group, self.generation,
                  self.device, self.context, self.compatibility)
        # Keep the original rejection behavior for malformed/unhashable fields.
        if (type(self.rank) is int and type(self.world_size) is int
                and type(self.device) is int and type(self.group) is str
                and type(self.generation) is str and type(self.context) is str
                and type(self.compatibility) is str):
            _validate_scope(*values)
        else:
            _validate_scope.__wrapped__(*values)

    def require_same(self, other):
        self.validate()
        if self is other:
            return
        if not isinstance(other, BindingScope):
            raise ValueError('missing binding scope')
        other.validate()
        if self != other:
            raise ValueError('binding scope/rank/group/generation/device/context mismatch')
