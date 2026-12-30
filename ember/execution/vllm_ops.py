"""Worker-only bindings to native CUDA operators. No vLLM Python imports."""
from functools import lru_cache
from hashlib import file_digest
import os
from pathlib import Path


def library_root():
    root = os.environ.get('EMBER_VLLM_OPS_DIR')
    if root:
        return Path(root).resolve(strict=True)
    from importlib.metadata import distribution
    return Path(distribution('vllm').locate_file('vllm')).resolve(strict=True)


@lru_cache(maxsize=2)
def load_library(path):
    import torch
    with path.open('rb') as f:
        digest = file_digest(f, 'sha256').hexdigest()
    torch.ops.load_library(str(path))
    return digest


def preload():
    root = library_root()
    return (load_library(root / '_C_stable_libtorch.abi3.so'),
            load_library(root / 'vllm_flash_attn/_vllm_fa3_C.abi3.so'))


class DenseOperators:
    """Fixed rotary table and read-only scales shared by the two execution streams."""
    def __init__(self, config, model, device):
        import torch
        if (model.head_dim != 128 or not model.qk_norm or model.rope_scaling
                or model.attention_bias or model.weight_format):
            raise ValueError('vLLM operators require unquantized, unbiased GQA with 128-wide unscaled RoPE')
        digest, attention = preload()
        self.run = torch.ops._C.rms_norm.default
        self.add = torch.ops._C.fused_add_rms_norm.default
        self.silu = torch.ops._C.silu_and_mul.default
        self.rotate = torch.ops._C.fused_qk_norm_rope.default
        self.store = torch.ops._C_cache_ops.reshape_and_cache_flash.default
        self.block_size = config.block_size
        self.query_view = config.fa3_query_view
        self.qkv_contract = dict(backend='vllm', query_owner='packed-qkv' if self.query_view else 'private-copy',
                                 norm_boundary='fused-qk-rope', kv_write='reshape_and_cache_flash')
        self.contract = dict(version=1, backend='vllm', sha256=digest, fa3_sha256=attention,
            bindings=[str(op._schema) for op in (self.run, self.add, self.silu, self.rotate,
                                                self.store, torch.ops._vllm_fa3_C.fwd.default)])
        self.contract.update(fa3_decode_splits=config.fa3_decode_splits,
                             fa3_decode_schedule=config.fa3_decode_schedule)
        if self.query_view:
            self.contract['fa3_query_view'] = True
        if config.fa3_decode_schedule == 'step':
            self.contract['bindings'].append(str(torch.ops._vllm_fa3_C.get_scheduler_metadata.default._schema))
        dim = model.head_dim
        freq = model.rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        phase = torch.outer(torch.arange(config.max_context, dtype=torch.float32), freq)
        self.table = torch.cat((phase.cos(), phase.sin()), -1).to(device=device, dtype=torch.bfloat16)
        self.scale = torch.ones(1, dtype=torch.float32, device=device)

    def register_resources(self, resources):
        resources.tensor('operators:rope', self.table, owner='model', content='external')
        resources.tensor('operators:scale', self.scale, owner='model', content='external')

    def activate(self, gate_up, *, out):
        self.silu(out, gate_up)

    def rmsnorm(self, x, weight, eps):
        out = x.new_empty(x.shape)
        self.run(out, x, weight, eps)
        return out

    def prepare(self, qkv, qw, kw, positions, slots, key, value, h, k, dim, eps, theta, *, kv_only=False):
        self.rotate(qkv, h, k, k, dim, eps, qw, kw, self.table, True, positions)
        q, keys, values = qkv.view(-1, h + 2*k, dim).split((h, k, k), dim=1)
        page = self.block_size if key.shape[0] > 1 else 1
        self.store(keys, values, key.view(-1, page, k, dim), value.view(-1, page, k, dim),
                   slots, 'auto', self.scale, self.scale)
        if kv_only:
            return None
        # The packed view keeps QKV live through FA3, including one-row graphs.
        if self.query_view:
            return q
        import torch
        return q.clone(memory_format=torch.contiguous_format)


def pack_pages(packet, capacity, page_size, qo, kv, indices, last):
    """Convert Ember page lists once per step. Preserve the original physical page IDs."""
    n = len(last)
    packet[:n+1] = qo
    lengths = packet[capacity+1:2*capacity+1]
    pages = packet[2*capacity+1:].reshape(capacity, -1)
    for i in range(n):
        begin, end = kv[i], kv[i+1]
        pages[i, :end-begin] = indices[begin:end]
        lengths[i] = (end-begin-1) * page_size + last[i]


class PagedFA3:
    """One fixed device packet per graph slot. No vLLM scheduler or attention context."""
    _backend = 'vllm-fa3'
    scheduler_metadata = None

    def __init__(self, config, capacity, *, decode=False, graph_rows=None):
        import torch
        self.capacity = capacity
        self.max_context = config.max_context
        self.decode = decode
        # The same captured shape can serve a different ragged split on every replay.
        self.query_bound = graph_rows
        columns = (config.max_context + config.block_size - 1) // config.block_size
        size = capacity * (2 + columns) + 1
        self._int_workspace_buffer = torch.zeros(size, device='cuda', dtype=torch.int32)
        self.host_tensor = torch.zeros(size, dtype=torch.int32, pin_memory=True)
        self.host = self.host_tensor.numpy()
        self.sent = torch.cuda.Event()
        self.fwd = torch.ops._vllm_fa3_C.fwd.default
        self.num_splits = config.fa3_decode_splits if decode else 1
        self.schedule = (torch.ops._vllm_fa3_C.get_scheduler_metadata.default
                         if decode and config.fa3_decode_schedule == 'step' else None)
        self._plan_info = (capacity, columns, config.block_size)
        if graph_rows:
            self._plan_info += (graph_rows,)

    def plan(self, *args, page_size, **kwargs):
        if self.decode:
            kv, indices, last = args
            qo = range(len(last) + 1)
            self.max_q = 1
        else:
            offsets, kv, indices, last = args
            qo = offsets.numpy()
            self.max_q = self.query_bound or int((qo[1:] - qo[:-1]).max())
        if not self.sent.query():
            self.sent.synchronize()
        pack_pages(self.host, self.capacity, page_size, qo, kv.numpy(), indices.numpy(), last.numpy())
        device = self._int_workspace_buffer
        device.copy_(self.host_tensor, non_blocking=True)
        self.sent.record()
        n, b = len(last), self.capacity
        self.offsets = device[:n+1]
        self.lengths = device[b+1:b+1+n]
        self.pages = device[2*b+1:].view(b, -1)[:n]
        if self.decode and self.schedule is not None:
            # One live schedule per padded bucket and step, shared by every layer.
            # The initial plan owns the exact ABI-sized tensor pinned by SAVE/LOAD.
            dim = kwargs['head_dim']
            schedule = self.schedule(
                n, 1, self.max_context, kwargs['num_qo_heads'], kwargs['num_kv_heads'],
                dim, dim, kwargs['kv_data_type'], self.lengths, self.offsets,
                None, None, None, None, page_size, 0, True, -1, -1, False, self.num_splits, None, 0)
            if self.scheduler_metadata is None:
                self.scheduler_metadata = schedule
            else:
                self.scheduler_metadata.copy_(schedule)

    def run(self, query, cache, *, out=None):
        k, v = cache
        result, *_ = self.fwd(query, k, v, None, None, None, out, self.offsets, None, None,
                              None, self.lengths, self.max_q, self.max_context, self.pages,
                              None, None, None, None, None, None, None, None,
                              query.shape[-1] ** -0.5, True, -1, -1, 0., False, self.scheduler_metadata,
                              self.num_splits, None, 0, None, 1, 0, None)
        return result
