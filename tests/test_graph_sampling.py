"""Sampling ownership must not skip graph execution or device completion."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ember.graphs.graph_manager import GraphManager
from ember.scheduling.scheduler import StepPlan, TokenTask


class GraphSamplingTests(unittest.TestCase):
    def test_prefill_and_non_owner_execute_without_sampling(self):
        for produce, owner in ((False, True), (True, False), (True, True)):
            with self.subTest(produce=produce, owner=owner):
                manager = object.__new__(GraphManager)
                manager.profile = False
                manager.execution = SimpleNamespace(plan_seconds=0, greedy_output=False)
                manager.mode = 'native'
                manager.attention_backend = 'torch'
                manager.graph_replay_buckets = {}
                manager.bucket_rows = (0, 1)
                output = Mock()
                output.__getitem__ = Mock(return_value=output)
                output.argmax.return_value.cpu.return_value.tolist.return_value = [3]
                graph = Mock()
                manager.entries = {1: SimpleNamespace(batch=1, graph=graph, output=output)}
                manager._fill = Mock()
                plan = StepPlan((TokenTask('r', 1, 0, 1, (1,), 1, produce),))
                with patch.object(torch.cuda, 'current_stream') as current_stream:
                    result = manager.execute(plan, use_graph=True, sample=owner)
                    manager._fill.assert_called_once_with(manager.entries[1], plan, track_copy=False, prepared=None)
                    graph.replay.assert_called_once()
                    if produce and owner:
                        self.assertEqual(result, {'r': 3})
                        output.argmax.assert_called_once()
                        current_stream.assert_not_called()
                    else:
                        self.assertEqual(result, {})
                        output.argmax.assert_not_called()
                        current_stream.return_value.synchronize.assert_called_once()


if __name__ == '__main__':
    unittest.main()
