"""Same batch-1 service entry for captured and independently built graph 63.

Disposable-worker experiment only. The adapters differ solely at graph replay.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


class _CurrentAdapter:
    def __init__(self, native):
        self.native = native

    def replay(self, forward_batch):
        self.native.replay_fast()


class _CapturedAdapter:
    def __init__(self, runner):
        graphs = runner.backend._graphs
        keys = [key for key in graphs if key.size == 1 and
                key.variant_label is None and key.attention_variant is None and
                key.logits_variant is None]
        if len(keys) != 1:
            raise ValueError('same-entry capture needs one default batch-1 graph')
        self.key = keys[0]
        self.backend = runner.backend
        output = self.backend._outputs[self.key]
        self.output_slot = output.next_token_logits[:1]
        if tuple(self.output_slot.shape) != (1, 151936):
            raise ValueError('unexpected captured logits output')

    def replay(self, forward_batch):
        self.backend.replay(self.key, forward_batch)


class Graph63SharedPathBridge:
    def __init__(self, model_runner, static, adapter, output_slot, mode, retained):
        self.model_runner = model_runner
        self.static = static
        self.adapter = adapter
        self.output_slot = output_slot
        self.mode = mode
        self.retained = retained
        self.capture_bs = [1]
        self.bs = 1
        self._closed = False
        self.replay_count = 0
        self.cpu_load_ns = []
        self.cpu_replay_ns = []
        self.gpu_events = []
        self.profile_dir = Path(os.environ['EMBER_GRAPH63_SHARED_PROFILE_DIR'])

    def can_run_graph(self, forward_batch):
        return (not self._closed
                and self.model_runner.decode_cuda_graph_runner is self
                and forward_batch.forward_mode.is_decode()
                and forward_batch.batch_size == 1
                and forward_batch.input_ids.numel() == 1
                and forward_batch.positions.numel() == 1
                and forward_batch.replace_embeds is None
                and forward_batch.spec_info is None
                and getattr(forward_batch, 'beam', None) is None
                and all(uid is None for uid in (forward_batch.lora_ids or ())))

    def execute(self, forward_batch, pp_proxy_tensors=None):
        if not self.can_run_graph(forward_batch) or pp_proxy_tensors is not None:
            raise ValueError('unsupported shared-path graph-63 batch')
        import torch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.utils.device_timer import device_timer_ctx

        timer = device_timer_ctx(
            self.model_runner.device_timer, forward_batch.forward_mode.name.lower())
        with self.static.model_context(), timer, self.static.backend.replay_session():
            t0 = time.perf_counter_ns()
            self.static.load_batch(forward_batch)
            t1 = time.perf_counter_ns()
            if self.static.bs != 1 or self.static.raw_num_token != 1:
                raise ValueError('shared-path replay changed shape')
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            self.adapter.replay(forward_batch)
            end.record()
            t2 = time.perf_counter_ns()
            if self.static.backend.supports_shared_read_events:
                self.static._publish_read_done(in_graph=False)
            output = LogitsProcessorOutput(next_token_logits=self.output_slot[:1])
            output = self.static._process_output_after_replay(output, forward_batch)
        self.cpu_load_ns.append(t1 - t0)
        self.cpu_replay_ns.append(t2 - t1)
        self.gpu_events.append((start, end))
        self.replay_count += 1
        if self.replay_count == 140:
            torch.cuda.synchronize()
            from sglang.srt.runtime_context import get_parallel
            rank = get_parallel().tp_rank
            data = {
                'mode': self.mode, 'rank': rank,
                'cpu_load_ns': self.cpu_load_ns,
                'cpu_replay_enqueue_ns': self.cpu_replay_ns,
                'gpu_replay_ms': [a.elapsed_time(b) for a, b in self.gpu_events],
                'profile_sync_at_replay': self.replay_count,
            }
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            (self.profile_dir / f'profile-rank-{rank}.json').write_text(
                json.dumps(data, indent=2) + '\n')
        if self.replay_count == 1:
            print(f'[Ember shared path] first {self.mode} batch-1 replay', flush=True)
        return output

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.mode == 'current':
            self.adapter.native.close()


def publish_current(model_runner, static, native, output_slot, retained):
    bridge = Graph63SharedPathBridge(
        model_runner, static, _CurrentAdapter(native), output_slot,
        'current', retained)
    manager = model_runner.graph63_owner_manager
    manager.register_serving_bridge(bridge)
    model_runner.decode_cuda_graph_runner = bridge
    model_runner.decode_cuda_graph_captured = True
    model_runner.decode_cuda_graph_capture_bs = [1]
    model_runner.graph63_current_graph_ready = True
    native.set_replay_guard(lambda: None)
    return bridge


def publish_captured(model_runner, static):
    adapter = _CapturedAdapter(static)
    bridge = Graph63SharedPathBridge(
        model_runner, static, adapter, adapter.output_slot,
        'capture', (static, adapter))
    model_runner.decode_cuda_graph_runner = bridge
    model_runner.decode_cuda_graph_captured = True
    model_runner.decode_cuda_graph_capture_bs = [1]
    return bridge
