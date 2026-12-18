"""Shared decoder checkpoint axes and local packed views. No backend imports."""


def head_partition(query, kv, tp, rank=0):
    """Return first logical KV head and number of complete heads on this rank."""
    if (not 0 <= rank < tp or min(query,kv)<1 or query%kv or query%tp
            or (kv%tp and tp%kv)):
        raise ValueError('attention heads are incompatible with tensor parallelism')
    count = max(1,kv//tp)
    return rank*kv//tp, count


def shard_axis(name):
    if any(f".{kind}." in name for kind in ("q_proj", "k_proj", "v_proj", "q_b_proj", "kv_b_proj", "gate_proj", "up_proj")):
        return 0
    if name.rsplit('.', 1)[0].endswith(('o_proj', 'down_proj')):
        return 1
    return None


def shard_bounds(name, shape, rank, world_size, local=None):
    if not 0 <= rank < world_size:
        raise ValueError("invalid rank")
    if local is not None and ('.k_proj.' in name or '.v_proj.' in name):
        width = local.head_dim
        heads, remainder = divmod(shape[0],width)
        first, count = head_partition(local.num_attention_heads*world_size,heads,world_size,rank)
        if remainder or count!=local.num_key_value_heads:
            raise ValueError('incompatible KV projection shape')
        return (slice(first*width,(first+count)*width),)+(slice(None),)*(len(shape)-1)
    axis = shard_axis(name)
    if axis is None:
        return tuple(slice(None) for _ in shape)
    if shape[axis] % world_size:
        raise ValueError(f"non-divisible checkpoint tensor: {name}")
    width = shape[axis] // world_size
    indices = [slice(None)] * len(shape)
    indices[axis] = slice(rank * width, (rank + 1) * width)
    return tuple(indices)


def packed_parameter(name, config):
    """Map one HF tensor directly into its rank-local packed parameter slice."""
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    width = config.intermediate_size
    for source, target, offset, size in (
        ('q_proj', 'qkv_proj', 0, q), ('k_proj', 'qkv_proj', q, kv),
        ('v_proj', 'qkv_proj', q + kv, kv), ('gate_proj', 'gate_up_proj', 0, width),
        ('up_proj', 'gate_up_proj', width, width),
    ):
        if f'.{source}.' in name:
            return name.replace(f'.{source}.', f'.{target}.'), slice(offset, offset + size)
    return name, slice(None)
