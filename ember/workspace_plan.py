"""Explicit attention scratch demands for the existing serial worker protocol.

Production shares only the exact GPU-qualified backend and execution signature.
Other configurations retain dedicated slots; no experimental CLI policy exists.
"""
from .resource_manifest import StorageSpec
from .resource_schema import ResourceSpec, ResourceUse, OperationSpec
from .resource_plan import compile_plan
from functools import lru_cache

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


def production_workspace_plan(buckets, *, prefill=False, signature=None):
    qualified = (tuple(buckets) == (1, 2, 4, 8, 16, 32, 64) and prefill
                 and signature in (QUALIFIED_SIGNATURE, QWEN_SIGNATURE, QWEN_LONG_SIGNATURE) and qualified_backend_files())
    return attention_workspace_plan(buckets, prefill=prefill,
                                    strategy='all-shared' if qualified else 'dedicated')


def compact_decode_int_qualified(buckets, signature):
    return (tuple(buckets) == (1, 2, 4, 8, 16, 32, 64)
            and signature in (QWEN_SIGNATURE, QWEN_LONG_SIGNATURE) and qualified_backend_files())


def tensor_core_decode_qualified(buckets, signature):
    return (tuple(buckets) == (1, 2, 4, 8, 16, 32, 64)
            and signature == QWEN_LONG_SIGNATURE and qualified_backend_files())


def bind_decode_int_workspace(wrapper, *, batch, max_context, num_qo_heads,
                              num_kv_heads, head_dim, page_size, dtype, disable_split_kv=True):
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
        page_size=page_size, q_data_type=dtype, kv_data_type=dtype, disable_split_kv=disable_split_kv)
    wrapper.reset_workspace_buffer(wrapper._float_workspace_buffer,
        torch.empty(int_bytes, dtype=torch.uint8, device=wrapper.device))


def tp_workspace_plan(config, local_model, *, capability, torch_version):
    """Plan before KV allocation; the execution plan consumes this same object."""
    bucket = 1
    buckets = []
    while bucket < config.max_batch:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(bucket)
    decode = buckets if config.attention == 'flashinfer' and not config.decode_fusion else ()
    signature = (config.world_size, config.max_batch, config.max_context, config.block_size,
        config.prefill_chunk_size, local_model.num_attention_heads, local_model.num_key_value_heads,
        local_model.head_dim, f'torch.{config.dtype}', config.decode_fastpath, capability, torch_version)
    return production_workspace_plan(decode,
        prefill=bool(config.prefill_chunk_size) and config.attention == 'flashinfer', signature=signature)
