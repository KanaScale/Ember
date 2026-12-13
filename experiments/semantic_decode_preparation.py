"""Pinned LOAD adapter: bind local resources without a discarded initial plan.

No saved pointers, workspace bytes, or plan vectors are copied from another
rank. The native request-time planner remains responsible for live metadata.
Only initialization is changed; this does not remove full-rank SAVE capture.
"""
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import time

from ember.research.decode_resources import DecodeRecipe, require_replay_plan, validate_resources

PINNED = {
    'flashinfer_decode': '38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3',
    'sglang_backend': '5e7669a2f8b947a51cc87b89bfa8646bd1bd43560e79373954c5fb94f0643236',
}
RESOURCE_FIELDS = {
    'float_workspace': '_float_workspace_buffer', 'int_workspace': '_int_workspace_buffer',
    'indptr': '_paged_kv_indptr_buf', 'indices': '_paged_kv_indices_buf',
    'last_page_len': '_paged_kv_last_page_len_buf', 'qo_indptr': '_qo_indptr_buf',
}


def resources(wrapper, rank):
    return {name: dict(owner=rank, device=t.device.index, address=t.data_ptr(),
                      bytes=t.numel() * t.element_size(), dtype=str(t.dtype),
                      contiguous=t.is_contiguous())
            for name, attr in RESOURCE_FIELDS.items()
            if (t := getattr(wrapper, attr, None)) is not None}


def bind(wrapper, recipe, torch, decode):
    """Resolve the FA2 implementation and bind current constructor-owned buffers."""
    recipe.validate()
    dtype = torch.bfloat16
    if (wrapper._jit_module is not None or wrapper._kv_layout != 'NHD'
            or wrapper._requested_backend not in ('auto', 'fa2')
            or not wrapper.is_cuda_graph_enabled or wrapper._fixed_batch_size != recipe.batch
            or wrapper._auto_prefers_cudnn(dtype, dtype, dtype, recipe.head_dim,
                recipe.qo_heads, recipe.kv_heads, recipe.batch, 1, 'NONE', -1, 0.0, 1,
                user_block_tables=False, declared_kv_len=None,
                fixed_split_size=None, disable_split_kv=False)):
        raise ValueError('wrapper cannot use the declared FA2 preparation contract')
    args = (dtype, dtype, dtype, torch.int32, recipe.head_dim, recipe.head_dim, 0, False, False)
    wrapper._cached_module = (decode.get_batch_prefill_module('fa2', *args, False, False)
                              if recipe.tensor_cores else decode.get_batch_decode_module(*args))
    wrapper._backend = 'fa2'
    wrapper._cached_q_data_type = wrapper._cached_kv_data_type = wrapper._cached_o_data_type = dtype
    wrapper._workspace_size = wrapper._float_workspace_buffer.numel()
    wrapper._batch_size, wrapper._num_qo_heads, wrapper._num_kv_heads = (
        recipe.batch, recipe.qo_heads, recipe.kv_heads)
    wrapper._block_tables = None
    wrapper._user_block_tables = False
    wrapper._max_kv_len = None
    wrapper._use_token_head_sf = False
    wrapper._cudnn_auto = False
    wrapper._cudnn_auto_frozen = False
    wrapper._xqa_mtp_decode_frozen = False
    wrapper._use_xqa_mtp_decode = False
    wrapper._q_len_per_req = 1
    wrapper._is_causal = False
    wrapper._pos_encoding_mode = 'NONE'
    wrapper._window_left, wrapper._window_right = -1, 0
    wrapper._logits_soft_cap = 0.0
    wrapper._sm_scale = wrapper._rope_scale = wrapper._rope_theta = None
    wrapper._plan_info = None  # Must be filled by native metadata planning before replay.


@contextmanager
def preparation_scope():
    mode = os.environ.get('EMBER_DECODE_RESOURCES')
    if not mode:
        yield
        return
    if mode not in ('observe', 'bind'):
        raise ValueError('unknown semantic decode mode')
    import torch
    import flashinfer.decode as decode
    from sglang.srt.layers.attention import flashinfer_backend as backend_module
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    from foundry.integration.sglang.config import get_graph_extension_mode
    if get_graph_extension_mode().value != 'load':
        raise ValueError('semantic preparation is LOAD-only')
    for name, module in [('flashinfer_decode', decode), ('sglang_backend', backend_module)]:
        if hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest() != PINNED[name]:
            raise ValueError(f'unsupported preparation source: {name}')
    rank = get_parallel().tp_rank
    cls = backend_module.FlashInferAttnBackend
    original = cls._create_decode_wrappers
    replay_original = FullCudaGraphBackend.replay
    records, bindings, checked = [], {}, set()
    output = Path(os.environ['EMBER_DECODE_RESOURCE_OUTPUT'])
    reference_root = os.environ.get('EMBER_DECODE_RESOURCE_REFERENCE')
    if mode == 'bind' and not reference_root:
        raise ValueError('binding requires a separately qualified local resource layout')
    reference = json.loads((Path(reference_root)/f'rank-{rank}.json').read_text()) if reference_root else None

    def create(self, bs, num_tokens):
        if (bs != num_tokens or self.num_wrappers != 1 or self.dispatch_reason is not None
                or self.use_sliding_window_kv_pool or get_parallel().tp_size != 4):
            raise ValueError('unsupported attention resource layout')
        wrappers = original(self, bs, num_tokens)  # Preserve exact native allocation order.
        w = wrappers[0]
        updater = self.indices_updater_decode
        if updater.data_type != torch.bfloat16 or updater.q_data_type != torch.bfloat16:
            raise ValueError('unsupported attention dtype')
        recipe = DecodeRecipe(bs, updater.num_qo_heads, updater.num_kv_heads,
                              updater.head_dim, bool(w.use_tensor_cores))
        local = resources(w, rank)
        validate_resources(recipe, rank, local)
        row = dict(recipe=asdict(recipe), identity=recipe.identity, resources=local)
        if reference:
            expected = next(r for r in reference['bindings'] if r['recipe']['batch'] == bs)
            if row != {k: expected[k] for k in row}:
                raise ValueError(f'current semantic resources differ from qualified layout: rank={rank} bs={bs}')
        native = w.begin_forward
        def initialize(*args, **kwargs):
            started = time.perf_counter()
            if mode == 'observe':
                result = native(*args, **kwargs)
            else:
                # This call is the initial, discarded plan in the LOAD capture loop.
                # Native updater still seeds buffers and native replay still replans.
                if (len(args) != 7 or tuple(args[3:]) != (recipe.qo_heads, recipe.kv_heads, 128, 1)
                        or kwargs.get('fixed_split_size') is not None):
                    raise ValueError('unexpected initial decode plan arguments')
                bind(w, recipe, torch, decode)
                result = None
            row['initialize_seconds'] = time.perf_counter() - started
            row['initial_plan_calls'] = int(mode == 'observe')
            records.append(row)
            bindings[bs] = (recipe, w)
            return result
        w.begin_forward = initialize
        return wrappers

    def replay(self, shape_key, static_forward_batch, **kwargs):
        # One-time readiness guard per graph, removed from the path after all
        # shapes have been checked. Ordinary request planning is not intercepted.
        bs = static_forward_batch.batch_size
        if bs not in checked:
            recipe, wrapper = bindings[bs]
            require_replay_plan(recipe, wrapper._plan_info)
            checked.add(bs)
            logging.getLogger(__name__).warning('[Ember decode first plan] rank=%s bs=%s ready=1', rank, bs)
            if len(checked) == len(bindings):
                FullCudaGraphBackend.replay = replay_original
        return replay_original(self, shape_key, static_forward_batch, **kwargs)

    cls._create_decode_wrappers = create
    FullCudaGraphBackend.replay = replay
    try:
        yield
        if len(records) != 64 or {r['recipe']['batch'] for r in records} != set(range(1, 65)):
            raise ValueError('incomplete decode resource bindings')
        result = dict(mode=mode, rank=rank, bindings=records,
                      initial_plan_calls=sum(r['initial_plan_calls'] for r in records),
                      initialize_seconds=sum(r['initialize_seconds'] for r in records),
                      full_model_capture_eliminated=False)
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank-{rank}.json').write_text(json.dumps(result, indent=2)+'\n')
        logging.getLogger(__name__).warning('[Ember decode preparation] %s', json.dumps(
            {k:v for k,v in result.items() if k != 'bindings'}))
    finally:
        cls._create_decode_wrappers = original
        # Keep the first-replay readiness guard until serving begins.
