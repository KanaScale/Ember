"""Graph and backend resource boundaries, without CUDA initialization."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ember.graphs.graph_manager import GraphManager
from ember.resources.resource_schema import ResourceSpec
from ember.resources.resource_manifest import StorageSpec
from ember.resources.resource_plan import compile_plan
from ember.resources.resource_runtime import BoundResourceSet
from tests.test_resource_schema import Provider, scope


class ResourceIntegrationTests(unittest.TestCase):
    def test_graph_destruction_precedes_backing_release(self):
        provider = Provider()
        bound = BoundResourceSet(compile_plan((ResourceSpec('scratch','test',StorageSpec('scratch',64,'uint8')),)),
                                 scope(),provider)
        bound.bind('scratch')
        bound.pin_graph('1',('scratch',))
        events=[]
        graph=Mock()
        def reset():
            self.assertEqual(provider.released,[])
            self.assertTrue(bound.graph_is_pinned('1'))
            events.append('destroy')
        graph.reset.side_effect=reset
        manager=object.__new__(GraphManager)
        manager.prefill_graphs = None
        manager.entries={1:SimpleNamespace(graph=graph)}
        manager.execution=SimpleNamespace(workspace_resources=bound,close_resources=bound.close,
            unpin_graph_resources=lambda bucket: bound.unpin_graph(str(bucket)))
        manager.close()
        self.assertEqual(events,['destroy'])
        self.assertEqual(provider.released,[4096])
        manager.close()
        self.assertEqual(provider.released,[4096])

    def test_failed_graph_destruction_does_not_release_address_lease(self):
        graph=Mock()
        graph.reset.side_effect=RuntimeError('driver error')
        manager=object.__new__(GraphManager)
        manager.prefill_graphs = None
        manager.entries={1:SimpleNamespace(graph=graph)}
        manager.execution=SimpleNamespace(workspace_resources=Mock(),close_resources=Mock(), unpin_graph_resources=Mock())
        with self.assertRaises(RuntimeError):
            manager.close()
        manager.execution.close_resources.assert_not_called()
        manager.execution.workspace_resources.unpin_graph.assert_not_called()
        manager.execution.unpin_graph_resources.assert_not_called()


if __name__ == '__main__':
    unittest.main()
