"""Restore may build early, but must not replay allocator events before warmup."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import Mock, patch

import torch
from ember.graphs.graph_manager import GraphManager
from ember.resources.workspace_plan import attention_workspace_plan


class RestoreOrderingTests(unittest.TestCase):
    def test_generic_restore_overlaps_warmup_but_handover_preserves_allocation_order(self):
        state = {"cursor": 100, "mapped": 100, "built": False, "warmed": False}
        state['build_waited'] = False
        class Pending:
            @property
            def build_seconds(self):
                state['build_waited'] = True
                return 0.01
        output = torch.zeros(1)
        manager = object.__new__(GraphManager)
        manager.prefill_graphs = None
        manager.mode, manager.archive = 'load', Path('/archive')
        manager.capture_stream = object()
        manager.materialize_seconds = {}
        plan = attention_workspace_plan((1,2,4), prefill=True, strategy='all-shared')
        manager.execution = SimpleNamespace(workspace_plan=plan,
            pin_graph_resources=Mock(), bind_execution_resources=Mock(),
            resources=SimpleNamespace(digest='resources', description=lambda: {'version': 1}))
        manager.entries = {n: SimpleNamespace(batch=n, pointers=lambda: {"input": 42})
                           for n in (1, 2, 4)}
        manager._resource_pointers = lambda: {"weight": 17}
        record = {"compatibility": {'resource_plan': plan.digest, 'execution_resources': 'resources'}, "buffers": {str(n): {"input": 42} for n in (1, 2, 4)},
                  "resources": {"weight": 17}, "final_alloc_offset": 1000,
                  'execution_resources': {'version': 1},
                  'resource_plan': json.loads(json.dumps(plan.description()))}

        def mapping(ranges, end):
            current = 100
            self.assertEqual(ranges, [(current, 1000 - current)])
            state['mapped'] = end
            return True

        def start(paths):
            self.assertEqual(state['cursor'], 100)
            self.assertEqual(state['mapped'], 1000)
            self.assertFalse(state['warmed'])
            self.assertEqual(len(paths), 3)
            state['built'] = True
            return Pending()

        warmup_order = []
        def warmup(entries=None):
            for entry in manager.entries.values() if entries is None else entries:
                warmup_order.append(entry.batch)
                self.assertTrue(state['built'])
                state['cursor'] += 100
            state['warmed'] = len(warmup_order) == 3

        def finish(pending, index):
            self.assertTrue(state['warmed'])
            self.assertEqual(state['cursor'], 400 + index * 200)
            state['cursor'] += 200
            return object(), output

        manager._warmup = warmup
        foundry = SimpleNamespace(graph=SimpleNamespace(), preallocate_cublas_workspaces=lambda: None,
            get_current_alloc_offset=lambda: state['cursor'], stop_allocation_region=Mock(),
            ops=SimpleNamespace(preallocate_ranges=mapping),
            CUDAGraph=SimpleNamespace(start_graph_builds=start, finish_one_graph_load=finish))
        with patch.dict(sys.modules, foundry=foundry), patch('torch.cuda.stream', return_value=nullcontext()), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime', return_value=record):
            manager.materialize({})
        self.assertEqual(state['cursor'], 1000)
        self.assertEqual(warmup_order, [1, 2, 4])
        self.assertEqual(manager.materialize_seconds['graph_build'], 0.01)
        self.assertTrue(all(entry.output is output for entry in manager.entries.values()))
        foundry.stop_allocation_region.assert_called_once()


if __name__ == '__main__':
    unittest.main()
