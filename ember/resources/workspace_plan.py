"""Explicit attention scratch demands for the existing serial worker protocol.

Production shares only the exact GPU-qualified backend and execution signature.
Other configurations retain dedicated slots; no experimental CLI policy exists.
"""
from .resource_manifest import StorageSpec
from .resource_schema import ResourceSpec, ResourceUse, OperationSpec
from .resource_plan import compile_plan
from dataclasses import dataclass
from functools import lru_cache
from ember.execution.decode_buckets import power_of_two_buckets

WORKSPACE_BYTES = 128 * 1024 * 1024
CAPABILITY = 'flashinfer-float-scratch-serial-v1'

# The installed 0.7.4 contains local changes; a package version alone is not a
# capability proof. Hash only the five backend files audited for this feature,
# once per worker. Other backends retain the original dedicated layout.
QUALIFIED_FILES = {
    'decode.py': '38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3',
    'prefill.py': '7dd28922ca85177d03294543d9ef44493627c99c5b4e4b4b49ad3a3bdfcf1c39',
    'data/include/flashinfer/attention/scheduler.cuh': '3c4207fcb75b7569efcb72bc6aa70c00b6d6f3f0939e0b11c3401988d12dc35d',
    'data/include/flashinfer/attention/decode.cuh': '20da60b7cde8170af9d025dc402672ebd6d1104a8101f035de064f49c900756c',
    'data/include/flashinfer/attention/prefill.cuh': '30b27d0b237ee155e25990b11893d5a5b026c86e7f02cf476d6ab5c621d22f72',
}
QUALIFIED_SIGNATURE = (4, 64, 64, 16, 128, 8, 1, 64, 'torch.bfloat16', True, (9, 0), '2.14.1+cu130')
QWEN_SIGNATURE = (4, 64, 64, 16, 128, 16, 2, 128, 'torch.bfloat16', True, (9, 0), '2.14.1+cu130')
QWEN_REPLICA_SIGNATURE = (1, 4, 4096, 16, 2048, 64, 8, 128, 'torch.bfloat16', True, (9, 0), '2.14.1+cu130')
QWEN_TP2_SIGNATURE = (2, 64, 4096, 16, 128, 32, 4, 128, 'torch.bfloat16', True, (9, 0), '2.14.1+cu130')
QWEN_LONG_SIGNATURE = (4, 64, 4096, 16, 128, 16, 2, 128, 'torch.bfloat16', True, (9, 0), '2.14.1+cu130')


@lru_cache(maxsize=1)
def qualified_backend_files():
    import hashlib
    import importlib.util
    from pathlib import Path
    spec = importlib.util.find_spec('flashinfer')
    if spec is None or spec.origin is None:
        return False
    root = Path(spec.origin).parent
    try:
        return all(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
                   for name, digest in QUALIFIED_FILES.items())
    except OSError:
        return False


def attention_workspace_plan(buckets, *, prefill=False, strategy='dedicated'):
    if strategy not in ('dedicated', 'decode-shared', 'all-shared'):
        raise ValueError('unknown workspace strategy')
    names = [f'decode.{batch}.float' for batch in buckets]
    if prefill:
        names.append('prefill.float')
    resources, operations = [], []
    for name in names:
        # Separate provider keys prevent prefill reuse in the decode-only step.
        owner = 'attention' if strategy == 'all-shared' or name != 'prefill.float' else 'prefill'
        resources.append(ResourceSpec(name, owner,
            StorageSpec(name, WORKSPACE_BYTES, 'uint8', alignment=16,
                        initialization='zero' if name != 'prefill.float' or strategy == 'all-shared' else 'workspace'),
            scope='bucket' if name.startswith('decode.') else 'rank',
            reuse='scratch', capability=CAPABILITY))
        # Each invocation is a completed scratch operation; the wrapper's int
        # workspace/plan/metadata are NOT included in this disposable region.
        for phase in ('plan', 'warmup', 'capture', 'execute', 'diagnose'):
            op = f'{name}.{phase}'
            operations.append(OperationSpec(op, (ResourceUse(name, 'scratch'),),
                serial_domain='worker-attention'))
    return compile_plan(resources, operations, share_scratch=strategy != 'dedicated',
                        capabilities=(CAPABILITY,))


@dataclass(frozen=True)
class AttentionPolicy:
    name: str
    shared_float: bool = False
    compact_decode: bool = False
    tensor_core: bool = False
    prime_during_build: bool = False

    def workspace(self, buckets, prefill):
        return attention_workspace_plan(buckets, prefill=prefill,
            strategy='all-shared' if self.shared_float and prefill else 'dedicated')


_DEFAULT = AttentionPolicy('dedicated')
# An operator sees local heads, rows and strides. Replica count and the
# sharding that produced these tensors do not participate in qualification.
# Scratch sharing and the decode kernel have separate lifetimes.
# Context is part of the captured workspace ABI. Only qualify the tested
# lengths for this local head geometry, regardless of the number of ranks.
_PAGED = {(QWEN_LONG_SIGNATURE[1], length, *QWEN_LONG_SIGNATURE[3:])
          for length in (QWEN_LONG_SIGNATURE[2], 40960)}
_SERIAL = {QUALIFIED_SIGNATURE[1:], QWEN_SIGNATURE[1:], *_PAGED}
_COMPACT = {QWEN_SIGNATURE[1:], *_PAGED}
_TC = {*_PAGED, QWEN_TP2_SIGNATURE[1:], QWEN_REPLICA_SIGNATURE[1:]}


def attention_policy(buckets, signature, saved=None):
    # Never upgrade a restored SIMT graph to a different kernel or scratch ABI.
    local = signature[1:] if signature else ()
    # Scratch and FA2 are prepared per shape. Intermediate rows do not
    # increase the maximum extent or change the serial execution domain.
    covered = (bool(local and buckets) and buckets[-1] == local[0]
               and set(power_of_two_buckets(local[0])).issubset(buckets))
    if saved == _DEFAULT.name:
        if local == QWEN_TP2_SIGNATURE[1:] and covered and qualified_backend_files():
            return AttentionPolicy('dedicated', prime_during_build=True)
        return _DEFAULT
    policy = _DEFAULT
    if covered and (local in _SERIAL or local in _TC):
        if qualified_backend_files():
            share, compact, tc = local in _SERIAL, local in _COMPACT, local in _TC
            name = ('shared' if share else 'dedicated') + ('-compact' if compact else '') + ('-tc' if tc else '')
            # Only these layouts have demonstrated enough allocator headroom
            # for eager initialization while Foundry replays offsets.
            concurrent = local in _PAGED or local == QWEN_TP2_SIGNATURE[1:]
            policy = AttentionPolicy(name, share, compact, tc, concurrent)
    if saved is not None and policy.name != saved:
        raise ValueError('Attention profile differs from SAVE for this device or backend')
    return policy


def production_workspace_plan(buckets, *, prefill=False, signature=None):
    return attention_policy(buckets, signature).workspace(buckets, prefill)


def compact_decode_int_qualified(buckets, signature):
    return attention_policy(buckets, signature).compact_decode


def tensor_core_decode_qualified(buckets, signature):
    return attention_policy(buckets, signature).tensor_core


def bind_decode_int_workspace(wrapper, *, batch, max_context, num_qo_heads,
                              num_kv_heads, head_dim, page_size, dtype, disable_split_kv=True, kv_dtype=None, window_left=-1):
    """Size once before plan/capture; each bucket retains its own plan state.

    Both qualified CUDA Graph paths fix the padded split capacity by batch and
    occupancy; runtime KV lengths only change the metadata inside that capacity.
    Query at the declared context bound; retain the existing float/KV budget.
    """
    import torch
    pages = (max_context + page_size - 1) // page_size
    indptr = torch.arange(batch + 1, dtype=torch.int32) * pages
    indices = torch.zeros(batch * pages, dtype=torch.int32)
    last = torch.full((batch,), (max_context - 1) % page_size + 1, dtype=torch.int32)
    _, int_bytes = wrapper.workspace_size(indptr, indices, last,
        num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        page_size=page_size, q_data_type=dtype, kv_data_type=kv_dtype or dtype,
        window_left=window_left, disable_split_kv=disable_split_kv)
    wrapper.reset_workspace_buffer(wrapper._float_workspace_buffer,
        torch.empty(int_bytes, dtype=torch.uint8, device=wrapper.device))


def plan_attention(config, local_model, *, capability, torch_version, saved=None, workspace=None):
    """Plan before KV allocation; the execution plan consumes this same object."""
    # Existing owner-KV archives reserved workspace for the global batch.
    buckets = config.decode_plan.sizes
    if config.ep_attention_dp and buckets == power_of_two_buckets(config.ep_local_batch):
        buckets = power_of_two_buckets(config.max_batch)
    decode = buckets if config.attention == 'flashinfer' and not config.decode_fusion else ()
    signature = (config.world_size, config.max_batch, config.max_context, config.block_size,
        config.prefill_chunk_size, local_model.num_attention_heads, local_model.num_key_value_heads,
        local_model.head_dim, f'torch.{config.dtype}', config.decode_fastpath, capability, torch_version)
    if hasattr(local_model,'latent_layout'):
        policy = AttentionPolicy('mla-serial-v1',shared_float=True)
        if saved is not None and saved!=policy.name:
            raise ValueError('MLA attention profile differs from SAVE')
    else:
        policy = attention_policy(decode, signature, saved)
    prefill = bool(config.prefill_chunk_size) and config.attention == 'flashinfer'
    return policy, workspace if workspace is not None else policy.workspace(decode, prefill)


def tp_workspace_plan(config, local_model, *, capability, torch_version):
    return plan_attention(config, local_model, capability=capability, torch_version=torch_version)[1]
