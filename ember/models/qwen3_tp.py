"""Qwen3 loading entry points; TP execution is shared with other dense models."""
from .qwen3 import Qwen3Config
from .dense_tp import (allocate_dense_tp, load_dense_tp, fill_dense_tp_weights,
    build_tp_model, checkpoint_shards, local_config, shard_axis, shard_bounds,
    packed_parameter, PackedAttention, PackedMLP, RowParallelLinear, FusedRMSNorm)

fill_qwen3_tp_weights = fill_dense_tp_weights


def allocate_qwen3_tp(directory, collective, **kwargs):
    return allocate_dense_tp(Qwen3Config.from_directory(directory), collective, **kwargs)


def load_qwen3_tp(directory, collective, **kwargs):
    return load_dense_tp(directory, Qwen3Config.from_directory(directory), collective, **kwargs)
