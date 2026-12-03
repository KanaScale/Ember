"""Qualified 804b Runtime adapter for the common batch-1 performance entry.

All 64 graphs stay live; this workload measures only batch-1 decode. Captured
and current paths share Graph63SharedPathBridge input preparation and timers.
"""
from experiments.graph63_sharedpath_bridge import Graph63SharedPathBridge


class _NativeAdapter:
    def __init__(self, graphs):
        self.graphs = graphs

    def replay(self, forward_batch):
        self.graphs[1][10].replay()


class CurrentSharedPathBridge(Graph63SharedPathBridge):
    def close(self):
        if self._closed:
            return
        self._closed = True
        for owners in self.adapter.graphs.values():
            owners[10].close()


def publish_current(runner, static, graphs, retained):
    if set(graphs) != set(range(1, 65)) or runner.graph63_decode_capture_calls != 0:
        raise ValueError('performance path requires all 64 independently built graphs')
    bridge = CurrentSharedPathBridge(runner, static, _NativeAdapter(graphs),
        static.buffers.next_token_logits_buffer[:1], 'current', retained)
    runner.graph63_owner_manager.register_serving_bridge(bridge)
    runner.decode_cuda_graph_runner = bridge
    runner.decode_cuda_graph_captured = True
    runner.decode_cuda_graph_capture_bs = [1]
    runner.graph63_current_graph_ready = True
    return bridge
