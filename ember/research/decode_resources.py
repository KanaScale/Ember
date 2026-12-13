"""Explicit, address-free recipe for LOAD-only FlashInfer decode resources.

This is a preparation contract, not a semantic ABI for opaque model kernels.
The allocator and each rank's graph bindings are still capture-backed.
"""
from dataclasses import asdict, dataclass
import hashlib
import json


@dataclass(frozen=True)
class DecodeRecipe:
    batch: int
    qo_heads: int
    kv_heads: int
    head_dim: int
    tensor_cores: bool
    dtype: str = 'bfloat16'
    page_size: int = 1
    backend: str = 'fa2'
    layout: str = 'NHD'

    def validate(self):
        if (type(self.batch) is not int or not 1 <= self.batch <= 64
                or type(self.qo_heads) is not int or type(self.kv_heads) is not int
                or self.kv_heads <= 0 or self.qo_heads % self.kv_heads
                or self.qo_heads <= 0 or self.head_dim != 128
                or type(self.tensor_cores) is not bool
                or (self.dtype, self.page_size, self.backend, self.layout)
                != ('bfloat16', 1, 'fa2', 'NHD')):
            raise ValueError('unsupported decode preparation recipe')

    @property
    def identity(self):
        self.validate()
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def validate_resources(recipe, rank, resources):
    recipe.validate()
    expected = {'float_workspace', 'int_workspace', 'indptr', 'indices', 'last_page_len'}
    if recipe.tensor_cores:
        expected.add('qo_indptr')
    if set(resources) != expected or type(rank) is not int or not 0 <= rank < 4:
        raise ValueError('incomplete resources or wrong rank')
    for name, value in resources.items():
        if (value['owner'] != rank or value['device'] != rank or value['address'] <= 0
                or value['bytes'] <= 0 or not value['contiguous']):
            raise ValueError(f'invalid local resource: {name}')
        if value['dtype'] != ('torch.uint8' if name.endswith('workspace') else 'torch.int32'):
            raise ValueError(f'wrong resource dtype: {name}')
        minimum = (recipe.batch + 1) * 4 if name in ('indptr', 'qo_indptr') else recipe.batch * 4
        if name.endswith('workspace'):
            minimum = 8 * 1024 * 1024 if name == 'int_workspace' else 16
        if value['bytes'] < minimum:
            raise ValueError(f'resource too small: {name}')


def require_replay_plan(recipe, plan_info):
    recipe.validate()
    if plan_info is None:
        raise RuntimeError('decode resource is bound but request metadata has not been planned')
