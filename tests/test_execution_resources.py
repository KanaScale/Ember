"""Execution resource semantics on CPU; no CUDA context required."""
import json
import unittest

import torch

from ember.resources.execution_resources import ExecutionResources
from tests.test_resource_schema import scope


class ExecutionResourceTests(unittest.TestCase):
    def test_alias_views_account_once_and_pin_real_storage(self):
        tensor = torch.arange(24).reshape(4, 6)
        resources = ExecutionResources(scope())
        resources.tensor('weight:a', tensor, owner='model', content='reload')
        resources.tensor('weight:tied', tensor.t(), owner='model', content='reload')
        resources.tensor('input', tensor[1:3, 1:5], owner='decode', bucket=4)
        resources.handle('tp', object(), owner='tp', pointers={'peer': 4096})
        resources.seal()
        self.assertEqual(resources.plan.storage_bytes, tensor.untyped_storage().nbytes())
        report = resources.memory_report()
        self.assertEqual(report['storage_bytes'], tensor.untyped_storage().nbytes())
        self.assertEqual(report['groups'], [{'memory':'host', 'owner':'model',
            'storage_bytes':192, 'storages':1, 'views':3}])
        self.assertEqual(resources.bound.addresses()['input'], tensor[1:3, 1:5].data_ptr())
        self.assertEqual(resources.views['weight:tied']['stride'], [1, 6])
        self.assertEqual(resources.addresses(), {'peer': 4096})
        with self.assertRaisesRegex(RuntimeError, 'not ready'):
            resources.bound.require(resources.ready_requirements, resources.scope)
        resources.publish_ready()
        resources.pin_graph(4)
        with self.assertRaisesRegex(RuntimeError, 'graphs still'):
            resources.close()
        resources.unpin_graph(4)
        resources.close()
        self.assertEqual(tensor.sum().item(), 276)
        self.assertFalse(resources.roots)
        self.assertFalse(resources.handles)

    def test_contract_excludes_addresses_but_detects_view_change(self):
        def create(shape):
            resources = ExecutionResources(scope())
            resources.tensor('weight', torch.empty(shape), owner='model', content='reload')
            resources.seal()
            return resources
        first, second, different = create((2, 4)), create((2, 4)), create((4, 2))
        self.assertEqual(first.digest, second.digest)
        self.assertNotEqual(first.digest, different.digest)
        self.assertEqual(first.description(), json.loads(json.dumps(first.description())))
        for resource in (first, second, different):
            resource.close()

    def test_bucket_pins_exclude_other_bucket_inputs(self):
        resources = ExecutionResources(scope())
        for bucket in (1, 4):
            resources.tensor(f'input:{bucket}', torch.zeros(bucket), owner='decode', bucket=bucket)
        resources.seal()
        resources.pin_graph(1)
        self.assertEqual(resources.bound._pins['1'], {'storage:input:1'})
        resources.unpin_graph(1)
        resources.close()

    def test_empty_model_buffer_keeps_shape_without_fake_allocation(self):
        resources = ExecutionResources(scope())
        resources.tensor('empty', torch.empty(0, 4), owner='model')
        resources.seal()
        self.assertEqual(resources.plan.storage_bytes, 0)
        self.assertEqual(resources.views['empty']['shape'], [0, 4])
        resources.close()


if __name__ == '__main__':
    unittest.main()
