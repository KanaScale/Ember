"""Routing/lifetime contract before the actual GPU serving acceptance."""
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from experiments.graph_multi_current_serving import publish_current_graphs


class MultiCurrentServingTest(unittest.TestCase):
    def test_exact_shape_routing_and_owner_invalidation(self):
        tensor = Mock()
        tensor.data_ptr.return_value = 1234
        static = NS(capture_bs=list(range(1, 65)), buffers=NS(next_token_logits_buffer=tensor))
        runner = NS(graph63_static_decode_runner=static, decode_cuda_graph_runner=None,
            graph63_decode_capture_calls=0, graph63_owner_manager=NS(register_serving_bridge=Mock()))
        natives = {bs: Mock() for bs in (1, 38, 39, 64)}
        graphs = {bs: (None,)*10+(native,) for bs, native in natives.items()}
        held = Mock()
        with tempfile.TemporaryDirectory() as output:
            bridge = publish_current_graphs(runner, static, graphs, ((None, None, held),), output, 0)
            def batch(bs):
                return NS(forward_mode=NS(is_decode=lambda: True), batch_size=bs,
                    input_ids=NS(numel=lambda: bs), positions=NS(numel=lambda: bs),
                    replace_embeds=None, spec_info=None, lora_ids=None)
            for bs in natives:
                self.assertTrue(bridge.can_run_graph(batch(bs)))
            self.assertFalse(bridge.can_run_graph(batch(2)))
            bridge.require_replay_live()
            held.require_live.assert_called_once()
            tensor.data_ptr.return_value = 5678
            with self.assertRaisesRegex(ValueError, 'graph set changed'):
                bridge.require_replay_live()
            bridge.close()
            bridge.close()
            self.assertFalse(bridge.can_run_graph(batch(64)))
            for native in natives.values():
                native.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
