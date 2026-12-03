"""Opt-in representative SAVE call scopes for selected decode graphs.

This observes an existing full capture on the representative rank.  It must
never be installed in a target rank's capture-free binding path.
"""

from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path

from experiments.trace_model_gemm_calls import cuda, graph_nodes


@contextmanager
def trace_scope():
    if os.environ.get("EMBER_TRACE_GRAPH63_MISSING") != "1":
        yield
        return

    import torch
    from cuda.bindings import driver
    from foundry.integration.sglang import graph_ops, runtime
    from foundry.integration.sglang.config import get_config, get_graph_extension_mode
    from sglang.srt.distributed.device_communicators import triton_symm_mem_ag
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if get_graph_extension_mode().value != "save":
        raise ValueError("missing-call trace requires independent SAVE")
    selection = os.environ.get('EMBER_TRACE_MISSING_INDICES', '63')
    selected = set(range(64)) if selection == 'all' else {
        int(value) for value in selection.split(',')}
    if not selected or any(index not in range(64) for index in selected):
        raise ValueError('invalid selected decode graph indices')
    # BaseFusedOp caches a bound _forward_method before capture. Replacing
    # forward_cuda afterwards cannot observe those calls; forward remains the
    # nn.Module dispatch entry and reaches the cached implementation.
    required = ((RMSNorm, "forward"),
                (FlashInferAttnBackend, "forward_decode"),
                (CustomAllReduceV2, "custom_all_reduce"),
                (VocabParallelEmbedding, "forward"),
                (triton_symm_mem_ag, "all_gather_inner"),
                (LogitsProcessor, "forward"))
    for owner, name in required:
        if not callable(getattr(owner, name, None)):
            raise ValueError(f"pinned graph-63 call hook missing: {owner}.{name}")
    original_capture = graph_ops.capture_graph

    def tensor_meta(value):
        if isinstance(value, torch.Tensor):
            return {"shape": list(value.shape), "stride": list(value.stride()),
                    "dtype": str(value.dtype), "device": str(value.device),
                    "address_observation_only": value.data_ptr()}
        if isinstance(value, (tuple, list)):
            return [tensor_meta(v) for v in value]
        if isinstance(value, dict):
            return {str(k): tensor_meta(v) for k, v in value.items()}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return {"type": type(value).__qualname__}

    def attention_meta(args, kwargs):
        from flashinfer import utils as flashinfer_utils

        backend, q, _k, _v, layer = args[:5]
        wrapper = backend.forward_metadata.decode_wrappers[
            backend._get_wrapper_idx(layer)]
        plan_source = getattr(wrapper, '_plan_info', None)
        try:
            plan = tuple(int(value) for value in plan_source)
        except (TypeError, ValueError) as error:
            raise ValueError(f'current FlashInfer decode plan is not iterable: '
                             f'{type(plan_source).__qualname__}') from error
        if len(plan) != 15:
            raise ValueError(f'current FlashInfer decode plan has {len(plan)} fields, expected 15')
        if (getattr(wrapper, '_backend', None) != 'fa2' or
                getattr(wrapper, 'use_tensor_cores', None) is not True or
                getattr(wrapper, '_kv_layout', None) != 'NHD'):
            raise ValueError('graph-63 FlashInfer specialization changed')
        alibi = flashinfer_utils._cache_buf.get(
            (f'alibi_slopes_{layer.tp_q_head_num}', q.device))
        if alibi is None:
            raise ValueError('current FlashInfer alibi buffer was not cached by dispatch')
        return {
            'layer_id': layer.layer_id,
            'wrapper_backend': wrapper._backend,
            'plan_info': list(plan),
            'jit_module_type': type(wrapper._cached_module).__qualname__,
            'jit_module_uri': str(getattr(wrapper._cached_module, 'uri', '')),
            'query_contiguous': q.is_contiguous(),
            'kv_cache': tensor_meta(backend.kv_layers.read(layer.layer_id).kv()),
            'float_workspace': tensor_meta(wrapper._float_workspace_buffer),
            'int_workspace': tensor_meta(wrapper._int_workspace_buffer),
            'qo_indptr': tensor_meta(wrapper._qo_indptr_buf),
            'kv_indptr': tensor_meta(wrapper._paged_kv_indptr_buf),
            'kv_indices': tensor_meta(wrapper._paged_kv_indices_buf),
            'kv_last_page_len': tensor_meta(wrapper._paged_kv_last_page_len_buf),
            'alibi_slopes': tensor_meta(alibi),
            'scale': layer.scaling,
            'k_scale': layer.k_scale_float,
            'v_scale': layer.v_scale_float,
            'logits_soft_cap': layer.logit_cap,
            'window_left': wrapper._window_left,
            'rope_scale': wrapper._rope_scale,
            'rope_theta': wrapper._rope_theta,
        }

    def capture(pool, stream, forward_fn):
        index = runtime.get_state().capture_index
        if index not in selected or not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
            return original_capture(pool, stream, forward_fn)
        calls = []
        patches = []

        def install(owner, name, scope, metadata=None):
            original = getattr(owner, name)

            @wraps(original)
            def observed(*args, **kwargs):
                state = cuda(driver, "cuStreamGetCaptureInfo", torch.cuda.current_stream().cuda_stream)
                if int(state[0]) != 1:
                    return original(*args, **kwargs)
                graph = state[2]
                before = {int(n) for n in graph_nodes(driver, graph)}
                result = original(*args, **kwargs)
                new = [int(n) for n in graph_nodes(driver, graph) if int(n) not in before]
                if new:
                    meta = metadata(args, kwargs) if metadata else {}
                    calls.append({"scope": scope, "node_handles": new,
                                  "metadata": meta, "inputs": tensor_meta(args[1:] if isinstance(owner, type) else args),
                                  "kwargs": tensor_meta(kwargs), "outputs": tensor_meta(result)})
                return result

            setattr(owner, name, observed)
            patches.append((owner, name, original))

        # The selected scopes are deliberately coarse.  The offline join
        # filters their nodes by independently verified kernel family.
        install(RMSNorm, "forward", "norm",
                lambda a, k: {"module": type(a[0]).__qualname__,
                              "epsilon": a[0].variance_epsilon,
                              "weight": tensor_meta(a[0].weight)})
        install(FlashInferAttnBackend, "forward_decode", "attention", attention_meta)
        install(CustomAllReduceV2, "custom_all_reduce", "push")
        install(VocabParallelEmbedding, "forward", "embedding",
                lambda a, k: {"weight": tensor_meta(a[0].weight),
                              "shard_indices": tensor_meta(vars(a[0].shard_indices))})
        install(triton_symm_mem_ag, "all_gather_inner", "all_gather")
        install(LogitsProcessor, "forward", "softcap")

        handles = []

        def traced_forward():
            result = forward_fn()
            state = cuda(driver, "cuStreamGetCaptureInfo", torch.cuda.current_stream().cuda_stream)
            handles.extend(int(n) for n in graph_nodes(driver, state[2]))
            return result

        try:
            graph, output = original_capture(pool, stream, traced_forward)
        finally:
            for owner, name, original in reversed(patches):
                setattr(owner, name, original)
        by_handle = {handle: i for i, handle in enumerate(handles)}
        if len(by_handle) != len(handles):
            raise ValueError("capture returned duplicate graph node handles")
        for call in calls:
            call["nodes"] = [by_handle[h] for h in call.pop("node_handles")]
        destination = Path(get_config().workspace_dir) / f"ember-missing-calls-{index}.json"
        destination.write_text(json.dumps({"version": 1, "capture_index": index,
            "graph_nodes": len(handles), "calls": calls,
            "full_capture_used": True, "rank_local_addresses_diagnostic_only": True}, indent=2) + "\n")
        return graph, output

    graph_ops.capture_graph = capture
    try:
        yield
    finally:
        graph_ops.capture_graph = original_capture
