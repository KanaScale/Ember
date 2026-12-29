"""Lower packed TP initialization and the eager kernel ABI during SAVE."""
from hashlib import sha256
from pathlib import Path

import torch


def _sources(external=False):
    root = Path(__file__).resolve().parents[1]
    operators = ('execution/vllm_ops.py',) if external else ('models/prefill_prepare.py', 'models/residual_norm.py')
    return {f: sha256((root/f).read_bytes()).hexdigest() for f in ('execution/greedy_kernels.py', *operators)}


def _signature(c, cache, width, rank, world, external=False):
    storage = dict(kv_dtype=str(cache.key.dtype)) if cache.key.dtype==torch.float8_e4m3fn else {}
    return dict(**storage, torch=str(torch.__version__), cuda=torch.version.cuda, sources=_sources(external),
                capability=list(torch.cuda.get_device_capability()), rank=rank, world=world,
                width=width, vocab=c.vocab_size, dim=c.head_dim, heads=c.num_attention_heads,
                kv_heads=c.num_key_value_heads, eps=c.rms_norm_eps, theta=c.rope_theta,
                key_stride=cache.key.stride(1), value_stride=cache.value.stride(1))


def _writer(path,kernels):
    def emit(name, kernel, count):
        meta = kernel.metadata
        args = [a for a in kernel.src.signature.values() if a != 'constexpr']
        if (len(args) != count or not all(a.startswith('*') for a in args)
                or meta.num_ctas != 1 or meta.launch_pdl or meta.launch_cooperative_grid
                or meta.global_scratch_size or meta.profile_scratch_size):
            raise ValueError(f'unsupported static launch ABI for {name}: {args}')
        data = kernel.asm['cubin']
        (path/(name+'.cubin')).write_bytes(data)
        kernels[name] = dict(symbol=kernel.name, warps=meta.num_warps, shared=meta.shared,
                             sha256=sha256(data).hexdigest(), size=len(data))
    return emit


def _compile_selection(emit,c,width,primary):
    import triton
    from .greedy_kernels import _local_candidate, _select_candidates
    bf, fp, idx = torch.bfloat16, torch.float32, torch.int64
    start = primary.rank * width
    valid = min(width, max(0, c.vocab_size - start))
    emit('candidate', _local_candidate.warmup(
        bf, fp, width, valid, start, c.vocab_size, triton.next_power_of_2(max(1, valid)),
        num_warps=16 if valid > 16384 else 4, grid=(1,)), 2)
    emit('select', _select_candidates.warmup(
        fp, idx, None, primary.world_size, triton.next_power_of_2(primary.world_size),
        num_warps=4, grid=(1,)), 2)


def compile_startup(path, model, cache, primary, private):
    """Triton specializes on the exact local layout. Only pointer arguments remain."""
    c, width = model.config, model.lm_head.out_features
    external = hasattr(model, 'dense_ops')
    signature = _signature(c, cache, width, primary.rank, primary.world_size, external)
    kernels = {}

    emit = _writer(path,kernels)

    if not external:
        from ember.models.prefill_prepare import _prepare
        h, k, dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        bf, idx = torch.bfloat16, torch.int64
        for kv_only in (False, True):
            emit('kv' if kv_only else 'qkv', _prepare.warmup(
                bf, bf, bf, idx, idx, bf, cache.key.dtype, cache.value.dtype, h, k, dim, c.rms_norm_eps, c.rope_theta,
                (h+2*k)*dim, signature['key_stride'], signature['value_stride'], kv_only, False, False,
                num_warps=4, enable_fp_fusion=False, grid=(1, k if kv_only else h+k)), 8)
    _compile_selection(emit,c,width,primary)
    return dict(version=2 if external else 1, decode=getattr(primary, 'image_plan', None),
                prefill=getattr(private, 'image_plan', None),
                kernels=kernels, signature=signature)


class Operators:
    """Current-device owners for the four archived cubins. No Triton cache or JIT."""

    names = {'kv','qkv','candidate','select'}

    def __init__(self, path, plan):
        self.path, self.plan = path, plan
        self.modules = []
        self.functions = {}
        expected = {'candidate', 'select'} if plan.get('version', 1) == 2 else self.names
        if set(plan['kernels']) != expected:
            raise ValueError('incomplete image kernel set')
        for name, desc in plan['kernels'].items():
            if sha256((path/(name+'.cubin')).read_bytes()).hexdigest() != desc['sha256']:
                raise ValueError(f'image kernel checksum mismatch: {name}')

    def bind(self, model, cache, group):
        if (self.plan.get('version', 1) == 2) != hasattr(model, 'dense_ops'):
            raise ValueError('image operator backend differs from SAVE')
        if self.plan['signature'] != _signature(model.config, cache, model.lm_head.out_features,
                                                 group.rank, group.world_size, hasattr(model, 'dense_ops')):
            raise ValueError('image kernel signature differs from SAVE')
        return self._load()

    def _load(self):
        from torch._C import _StaticCudaLauncher as driver
        device = torch.cuda.current_device()
        self.launch = driver._launch_kernel
        for name, desc in self.plan['kernels'].items():
            module, function, _, _ = driver._load_kernel(str(self.path/(name+'.cubin')),
                                                        desc['symbol'], desc['shared'], device)
            self.modules.append(module)
            self.functions[name] = function, desc['warps'], desc['shared']
        return len(self.modules)

    def close(self):
        from torch._C import _StaticCudaLauncher as driver
        self.functions.clear()
        while self.modules:
            driver._unload_kernel(self.modules.pop())

    def _run(self, key, rows, columns, types, args):
        fn, warps, shared = self.functions[key]
        # Triton CUDA ABI includes null global/profile scratch pointers.
        self.launch(fn, rows, columns, 1, warps, shared, types, args, torch.cuda.current_stream().cuda_stream)

    def prepare(self, qkv, qw, kw, positions, slots, key, value, h, k, dim, eps, theta, *, kv_only=False):
        rows = qkv.shape[0]
        q = qkv.new_empty((0,) if kv_only else (rows, h, dim))
        self._run('kv' if kv_only else 'qkv', rows, k if kv_only else h+k, 'OOOOOOOOOO',
                  (qkv, qw, kw, positions, slots, q, key, value, None, None))
        return q

    def local_candidate(self, logits, start, vocab_size):
        rows = logits.reshape(-1, logits.shape[-1])
        result = rows.new_empty((rows.shape[0], 4), dtype=torch.float32)
        self._run('candidate', len(rows), 1, 'OOOO', (rows, result, None, None))
        return result

    def select_candidates(self, candidates):
        rows = candidates.shape[1]
        result = candidates.new_empty((rows,), dtype=torch.long)
        self._run('select', rows, 1, 'OOOO', (candidates, result, None, None))
        return result
