"""Normal SGLang input preparation with current native graphs for each batch.

Qualified disposable Qwen3 TP4 worker only. The owner manager forbids model
mutation while this bridge holds the current graph set.
"""
from collections import Counter
import json
from pathlib import Path


class CurrentMultiGraphDecodeBridge:
    def __init__(self, runner, static, graphs, retained, output_dir, rank):
        if (runner.graph63_static_decode_runner is not static
                or runner.decode_cuda_graph_runner is not None
                or runner.graph63_decode_capture_calls != 0
                or not graphs or any(bs not in static.capture_bs for bs in graphs)):
            raise ValueError('current graph set needs fresh static preparation')
        self.model_runner, self.static = runner, static
        self.graphs, self.retained = dict(graphs), retained
        self.capture_bs = sorted(graphs)
        self.bs = 0
        self._closed = False
        self.counts = Counter()
        self.output_slot = static.buffers.next_token_logits_buffer
        self.output_pointer = self.output_slot.data_ptr()
        self.record_path = Path(output_dir) / f'serving-rank-{rank}.json'

    def require_replay_live(self):
        if (self._closed
                or self.model_runner.decode_cuda_graph_runner is not self
                or self.model_runner.graph63_static_decode_runner is not self.static
                or self.static.buffers.next_token_logits_buffer.data_ptr() != self.output_pointer):
            raise ValueError('current serving graph set changed')
        self.retained[-1][2].require_live()

    def can_run_graph(self, batch):
        return (not self._closed
                and self.model_runner.decode_cuda_graph_runner is self
                and batch.forward_mode.is_decode()
                and batch.batch_size in self.graphs
                and batch.input_ids.numel() == batch.batch_size
                and batch.positions.numel() == batch.batch_size
                and batch.replace_embeds is None and batch.spec_info is None
                and getattr(batch, 'beam', None) is None
                and all(uid is None for uid in (batch.lora_ids or ())))

    def execute(self, forward_batch, pp_proxy_tensors=None):
        if not self.can_run_graph(forward_batch) or pp_proxy_tensors is not None:
            raise ValueError('unsupported current multi-graph serving request')
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.utils.device_timer import device_timer_ctx
        with self.static.model_context(), device_timer_ctx(
                self.model_runner.device_timer, forward_batch.forward_mode.name.lower()
                ), self.static.backend.replay_session():
            self.static.load_batch(forward_batch)
            self.bs = self.static.bs
            if self.bs != forward_batch.batch_size or self.static.raw_num_token != self.bs:
                raise ValueError('current native graph requires exact unpadded batch')
            self.require_replay_live()
            self.graphs[self.bs][10].replay()
            if self.static.backend.supports_shared_read_events:
                self.static._publish_read_done(in_graph=False)
            output = LogitsProcessorOutput(
                next_token_logits=self.output_slot[:self.static.raw_num_token])
            output = self.static._process_output_after_replay(output, forward_batch)
        self.counts[self.bs] += 1
        # Correctness-run evidence, deliberately outside performance claims.
        self.record_path.write_text(json.dumps(dict(
            replay_counts=dict(self.counts),
            full_model_capture_calls=self.model_runner.graph63_decode_capture_calls)))
        return output

    def close(self):
        if self._closed:
            return
        self._closed = True
        for owners in self.graphs.values():
            owners[10].close()


def publish_current_graphs(runner, static, graphs, retained, output_dir, rank):
    bridge = CurrentMultiGraphDecodeBridge(runner, static, graphs, retained, output_dir, rank)
    runner.graph63_owner_manager.register_serving_bridge(bridge)
    runner.decode_cuda_graph_runner = bridge
    runner.decode_cuda_graph_captured = True
    runner.decode_cuda_graph_capture_bs = bridge.capture_bs
    runner.graph63_current_graph_ready = True
    return bridge
