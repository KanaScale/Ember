"""Prepare batch-2 FlashInfer metadata without a complete model capture.

This is a disposable-worker diagnostic. It observes the current rank's plan and
storage after the qualified batch-1 first-plan owner has been established.
"""
from __future__ import annotations

import time


def probe_batch2_plan(runner, held, batch_size=2):
    import torch
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.layers.attention import flashinfer_backend as flashinfer_module
    from sglang.srt.model_executor.forward_context import (
        ForwardContext, forward_context,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        get_or_create_global_graph_capture_stream,
    )

    held.require_live()
    static = runner.graph63_static_decode_runner
    backend = static.attn_backend
    if (batch_size not in range(2, 65) or static is not held.lease.decode_owner
            or backend.num_wrappers != 1
            or backend.decode_cuda_graph_metadata.get(batch_size) is not None
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError('batch-2 plan requires a fresh static decode owner')
    comm = __import__('sglang.srt.distributed.parallel_state', fromlist=['get_tp_group']).get_tp_group().ca_comm
    def registration():
        return (len(comm._pending_graph_inputs), comm._num_registered_rows)
    before = registration()
    if before[0]:
        raise ValueError('pending communication registration before batch-2 plan')
    capture_calls = runner.graph63_decode_capture_calls
    start = time.monotonic()
    with static.model_context():
        static.buffers.seq_lens.fill_(static.seq_len_fill_value)
        static.buffers.seq_lens_cpu.fill_(static.seq_len_fill_value)
        static.buffers.reset_index_buffers()
        with graph_capture(stream=get_or_create_global_graph_capture_stream()) as context:
            stream = context.stream
            with static.backend.capture_session(stream):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError('batch-2 metadata entered complete CUDA capture')
                batch, active_backend, proxy = static.capture_prepare(
                    batch_size, num_tokens=batch_size)
                if (active_backend is not backend or proxy is not None
                        or batch.forward_mode != ForwardMode.DECODE
                        or batch.batch_size != batch_size):
                    raise ValueError('batch-2 dummy decode metadata changed')
                with forward_context(ForwardContext(attn_backend=backend),
                                     forward_batch=batch):
                    static.tbo_plugin.capture_one_batch_size(
                        batch, num_tokens=batch_size)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    wrappers = backend.decode_cuda_graph_metadata.get(batch_size)
                    if (not isinstance(wrappers, list) or len(wrappers) != 1
                            or wrappers[0]._cached_module is None
                            or wrappers[0]._plan_info is None):
                        raise ValueError('batch-2 FlashInfer plan was not materialized')
                    wrapper = wrappers[0]
                    plan = tuple(int(value) for value in wrapper._plan_info)
                    if len(plan) != 15:
                        raise ValueError('batch-2 FlashInfer plan ABI changed')
                    backend.init_forward_metadata_out_graph(batch, in_capture=False)
                    if backend.decode_cuda_graph_metadata[batch_size][0] is not wrapper:
                        raise ValueError('batch-2 fast replan replaced wrapper')
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError('batch-2 metadata entered complete CUDA capture')
    torch.cuda.synchronize()
    if (registration() != before
            or runner.graph63_decode_capture_calls != capture_calls
            or flashinfer_module.global_override_indptr_cpu is not None
            or flashinfer_module.global_override_window_indptr_cpu is not None):
        raise ValueError('batch-2 metadata changed communication or capture state')
    held.require_live()
    return {
        'batch_size': batch_size, 'num_wrappers': 1, 'plan_words': len(plan),
        'plan': plan,
        'qo_indptr_shape': list(wrapper._qo_indptr_buf.shape),
        'kv_indptr_shape': list(wrapper._paged_kv_indptr_buf.shape),
        'kv_last_page_len_shape': list(wrapper._paged_kv_last_page_len_buf.shape),
        'seconds': time.monotonic() - start,
        'full_model_capture_calls': runner.graph63_decode_capture_calls,
    }
