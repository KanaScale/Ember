import gc
import unittest
import weakref
from unittest.mock import patch

from ember.resources.execution_resources import ExecutionResources
from ember.graphs.graph_memory import GraphMemory, _BorrowedCUDAStorage
from tests.test_resource_schema import scope


class GraphMemoryTests(unittest.TestCase):
    def test_load_rebinds_owner_without_creating_capture_pool(self):
        with patch('torch.cuda.graph_pool_handle', side_effect=AssertionError('LOAD allocation')):
            owner = GraphMemory('load')
        resources = ExecutionResources(scope())
        owner.register_resources(resources)
        resources.seal(); resources.publish_ready()
        resources.pin_graph(1); resources.pin_graph(64)
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            resources.close()
        resources.unpin_graph(1)
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            resources.close()
        resources.unpin_graph(64); resources.close()

    def test_borrowed_view_retains_graph_not_allocator_tensor(self):
        class Owner:
            pass
        class Tensor:
            def numel(self): return 8
            def element_size(self): return 2
            def data_ptr(self): return 4096
        graph, tensor = Owner(), Tensor()
        graph_ref, tensor_ref = weakref.ref(graph), weakref.ref(tensor)
        raw = _BorrowedCUDAStorage(tensor, graph)
        del graph, tensor
        gc.collect()
        self.assertIsNone(tensor_ref())
        self.assertIsNotNone(graph_ref())
        self.assertEqual(raw.__cuda_array_interface__['shape'], (16,))
        del raw
        gc.collect()
        self.assertIsNone(graph_ref())


if __name__ == '__main__': unittest.main()
