"""Physical remapping must not initialize valid-token storage redundantly."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from ember.cache.kv_residency import KVResidencyPlan
from ember.cache.kv_vmm import KVVirtualMemory


class KVInitializationTests(unittest.TestCase):
    def provider(self):
        memory = object.__new__(KVVirtualMemory)
        memory.plan = KVResidencyPlan(64, 129, 8192, 2 * 1024**2)
        memory.base = 0x600000000000
        memory.prop = memory.access = None
        memory.cuda = SimpleNamespace(**{name: Mock(return_value=(0,)) for name in
            ('cuMemUnmap', 'cuMemMap', 'cuMemRelease', 'cuMemSetAccess')},
            cuMemCreate=Mock(return_value=(0, 17)))
        memory.mapped = set()
        memory.commits = memory.releases = memory.peak_bytes = 0
        memory.zero = Mock()
        return memory

    def test_padding_initialized_dynamic_remap_preserves_address_contract(self):
        memory = self.provider()
        memory.update({'commit': [0, 1, 2], 'release': []})
        memory.zero.assert_called_once_with((0,))
        addresses = memory.addresses(1)
        memory.update({'commit': [1], 'release': [1, 2]})
        self.assertEqual(memory.addresses(1), addresses)
        self.assertEqual(memory.mapped, {0, 1})
        self.assertEqual(memory.report()['resident_bytes'], 2 * memory.plan.group_bytes)
        self.assertEqual(memory.releases, 2)
        memory.zero.assert_called_once_with((0,))

    def test_content_contract_requires_valid_extent_and_both_producers(self):
        contract = self.provider().plan.description()
        self.assertEqual(contract['zero_groups'], contract['pinned_groups'])
        self.assertEqual(contract['read_extent'], 'page-table-and-last-page-length')
        self.assertEqual(contract['content_producers'],
                         ['model-kv-write', 'cow-valid-prefix-copy'])


if __name__ == '__main__':
    unittest.main()
