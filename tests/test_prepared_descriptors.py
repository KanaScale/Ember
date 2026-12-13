import random
import unittest
from dataclasses import replace, FrozenInstanceError
from types import SimpleNamespace

from ember.bindings.binding_identity import BindingScope, require_hash
from ember.research.graph_template import KernelVariant
from ember.research.kernel_registry import _variant
from ember.resources.mapped_ranges import MappedRangeIndex
from experiments.graph63_current_tail_functions import CapturedPushFunction


class PreparedDescriptorTests(unittest.TestCase):
    def test_captured_push_owns_source_and_rejects_replaced_workspace(self):
        scope = BindingScope(0, 4, 'tp', 'generation', 0, 'context', 'model')
        workspace = object()
        comm = SimpleNamespace(disabled=False, _lease=SimpleNamespace(_workspace=workspace))
        record = dict(function_name='push', binary_handle=20,
                      parameter_spans=[[0, 80]], function_attributes=[0]*6)
        owner = CapturedPushFunction(scope, 'push', 'push', 10, 20, False,
            b'binary', 'a'*64, 7, ((0,80),), (0,)*6, None,
            SimpleNamespace(current_function_record=lambda *a: record),
            SimpleNamespace(raw_cuda_graph=lambda: 30), object(), (), comm, workspace, 30)
        owner.require_live(scope)
        comm._lease._workspace = object()
        with self.assertRaisesRegex(ValueError, 'owner changed'):
            owner.require_live(scope)
        comm._lease._workspace = workspace
        record['binary_handle'] = 21
        with self.assertRaisesRegex(ValueError, 'ABI/attributes changed'):
            owner.require_live(scope)

    def test_cached_values_do_not_accept_changed_or_malformed_descriptors(self):
        scope = BindingScope(0, 4, 'tp', 'generation', 0, 'context', 'model')
        scope.validate()
        scope.require_same(scope)
        for fields in ({'rank': True}, {'rank': 4}, {'group': []}, {'context': ' '}):
            with self.assertRaises(ValueError):
                replace(scope, **fields).validate()
        with self.assertRaises(ValueError):
            scope.require_same(replace(scope, generation='new'))
        variant = KernelVariant('a'*64, 'symbol', 'b'*64)
        _variant(variant)
        for fields in ({'binary_sha256': 'c'*63}, {'abi_sha256': []}, {'symbol': ' '}):
            with self.assertRaises(ValueError):
                _variant(replace(variant, **fields))

    def test_hash_language_unchanged(self):
        require_hash('0123456789abcdef'*4, 'hash')
        for value in ('a'*63, 'a'*65, 'A'*64, 'a'*63+'\n', '０'*64, b'a'*64, None):
            with self.assertRaises(ValueError):
                require_hash(value, 'hash')

    def test_range_index_matches_union_with_holes_and_adjacency(self):
        rng = random.Random(17)
        for _ in range(100):
            ranges = [(rng.randrange(60), rng.randrange(1, 12)) for _ in range(15)]
            index = MappedRangeIndex(ranges)
            mapped = {i for start, size in ranges for i in range(start, start+size)}
            for start in range(75):
                for length in (1, 2, 8, 16):
                    self.assertEqual(index.contains(start, start+length),
                                     all(i in mapped for i in range(start, start+length)))
            with self.assertRaises(FrozenInstanceError):
                index.starts = ()


if __name__ == '__main__':
    unittest.main()
