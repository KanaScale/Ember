"""Opt-in batch-1 serving bridge for the isolated graph-63 experiment.

The SGLang static runner still owns the normal per-step input and attention
metadata preparation. This bridge substitutes only the graph launch and logits
view. It is limited to an exclusive disposable worker without model mutation.
"""
from __future__ import annotations


class CurrentGraph63DecodeBridge:
    def __init__(self, model_runner, static_runner, native, output_slot,
                 retained_owners):
        if (model_runner.graph63_static_decode_runner is not static_runner
                or model_runner.decode_cuda_graph_runner is not None
                or model_runner.graph63_decode_capture_calls != 0
                or tuple(output_slot.shape) != (1, 151936)):
            raise ValueError('graph-63 serving bridge needs a fresh current graph')
        self.model_runner = model_runner
        self.static = static_runner
        self.native = native
        self.output_slot = output_slot
        self.retained_owners = retained_owners
        self.capture_bs = [1]
        self.bs = 1
        self._closed = False
        self.replay_count = 0

    def require_replay_live(self):
        """Cheap replay gate for the fixed, mutation-free serving experiment."""
        if (self._closed
                or self.model_runner.decode_cuda_graph_runner is not self
                or self.model_runner.graph63_static_decode_runner is not self.static):
            raise ValueError('graph-63 serving bridge changed')
        held = self.retained_owners[0]
        gate = self.retained_owners[-1][2]
        held.require_live()
        gate.require_local()
        if (self.static.buffers.next_token_logits_buffer.data_ptr()
                != self.output_slot.data_ptr()):
            raise ValueError('graph-63 logits output storage changed')

    def can_run_graph(self, forward_batch):
        if (self._closed
                or self.model_runner.graph63_static_decode_runner is not self.static
                or self.model_runner.decode_cuda_graph_runner is not self
                or not forward_batch.forward_mode.is_decode()
                or forward_batch.batch_size != 1
                or forward_batch.input_ids.numel() != 1
                or forward_batch.positions.numel() != 1
                or forward_batch.replace_embeds is not None
                or forward_batch.spec_info is not None
                or getattr(forward_batch, 'beam', None) is not None
                or any(uid is not None for uid in
                       (forward_batch.lora_ids or ()))):
            return False
        return True

    def execute(self, forward_batch, pp_proxy_tensors=None):
        if not self.can_run_graph(forward_batch) or pp_proxy_tensors is not None:
            raise ValueError('unsupported graph-63 serving batch')
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.utils.device_timer import device_timer_ctx

        timer = device_timer_ctx(
            self.model_runner.device_timer,
            forward_batch.forward_mode.name.lower())
        with self.static.model_context(), timer, self.static.backend.replay_session():
            # Use the framework's normal per-request copies and FlashInfer fast
            # replan. The native graph sees only this rank's stable buffers.
            self.static.load_batch(forward_batch)
            if self.static.bs != 1 or self.static.raw_num_token != 1:
                raise ValueError('graph-63 replay plan changed shape')
            self.native.replay_fast()
            if self.static.backend.supports_shared_read_events:
                # This native graph has no in-graph read-end marker. A same-
                # stream event after launch is the conservative WAR boundary.
                self.static._publish_read_done(in_graph=False)
            output = LogitsProcessorOutput(
                next_token_logits=self.output_slot[:self.static.raw_num_token])
            output = self.static._process_output_after_replay(
                output, forward_batch)
        self.replay_count += 1
        if self.replay_count == 1:
            print('[Ember graph63] first live batch-1 native replay', flush=True)
        return output

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.native.close()


def publish_current_graph63(model_runner, static_runner, native, output_slot,
                            retained_owners):
    """Publish only after all four ranks have built and validated the graph."""
    bridge = CurrentGraph63DecodeBridge(
        model_runner, static_runner, native, output_slot, retained_owners)
    owner_manager = getattr(model_runner, 'graph63_owner_manager', None)
    if owner_manager is None:
        raise ValueError('graph-63 serving bridge needs the held owner')
    owner_manager.register_serving_bridge(bridge)
    model_runner.decode_cuda_graph_runner = bridge
    # SGLang uses this field as a graph-availability flag as well as a capture
    # marker. The separate graph63_decode_capture_calls remains zero.
    model_runner.decode_cuda_graph_captured = True
    model_runner.decode_cuda_graph_capture_bs = [1]
    model_runner.graph63_current_graph_ready = True
    native.set_replay_guard(bridge.require_replay_live)
    return bridge
