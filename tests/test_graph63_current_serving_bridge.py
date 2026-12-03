"""Fixed batch-1 routing guard for the disposable current graph bridge."""
import unittest
from types import SimpleNamespace

from experiments.graph63_current_serving_bridge import publish_current_graph63


class Tensor:
    def __init__(self, n, shape=None):
        self.n = n
        self.shape = shape

    def numel(self):
        return self.n


class Native:
    def __init__(self):
        self.closed = False
        self.guard = None

    def set_replay_guard(self, guard):
        self.guard = guard

    def close(self):
        self.closed = True


class Mode:
    def is_decode(self):
        return True


class ServingBridgeTest(unittest.TestCase):
    def test_publishes_only_fixed_decode_shape_and_closes(self):
        static = object()
        registered = []
        runner = SimpleNamespace(
            graph63_static_decode_runner=static,
            decode_cuda_graph_runner=None,
            graph63_decode_capture_calls=0,
            graph63_owner_manager=SimpleNamespace(
                register_serving_bridge=registered.append),
        )
        native = Native()
        bridge = publish_current_graph63(
            runner, static, native, Tensor(151936, (1, 151936)), (object(),))
        self.assertEqual(registered, [bridge])
        self.assertIs(native.guard.__self__, bridge)
        batch = SimpleNamespace(
            forward_mode=Mode(), batch_size=1,
            input_ids=Tensor(1), positions=Tensor(1),
            replace_embeds=None, spec_info=None, beam=None, lora_ids=None,
        )
        self.assertTrue(bridge.can_run_graph(batch))
        self.assertEqual(runner.decode_cuda_graph_capture_bs, [1])
        self.assertEqual(runner.graph63_decode_capture_calls, 0)
        batch.batch_size = 2
        self.assertFalse(bridge.can_run_graph(batch))
        batch.batch_size = 1
        batch.spec_info = object()
        self.assertFalse(bridge.can_run_graph(batch))
        batch.spec_info = None
        bridge.close()
        self.assertFalse(bridge.can_run_graph(batch))
        self.assertTrue(native.closed)


if __name__ == '__main__':
    unittest.main()
