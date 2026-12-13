"""Check phase timing wiring without initializing CUDA."""

import unittest
from types import SimpleNamespace

from ember.graphs.graph_manager import GraphManager


class GraphTimingTests(unittest.TestCase):
    def test_native_materialize_reports_warmup_and_capture(self):
        events = []
        manager = GraphManager.__new__(GraphManager)
        manager.prefill_graphs = None
        manager.mode = "native"
        manager.materialize_seconds = {}
        manager.entries = {}
        manager.execution = SimpleNamespace(workspace_plan=SimpleNamespace(digest='test-plan'),
            bind_execution_resources=lambda entries: None, resources=SimpleNamespace(digest='resources'))
        manager._warmup = lambda: events.append("warmup")
        manager._capture_native = lambda: events.append("capture")
        manager.materialize({})
        self.assertEqual(events, ["warmup", "capture"])
        self.assertEqual(set(manager.materialize_seconds), {
            "execution_bind", "warmup", "native_capture", "total_graph_materialize",
        })
        self.assertTrue(all(value >= 0 for value in manager.materialize_seconds.values()))


if __name__ == "__main__":
    unittest.main()
