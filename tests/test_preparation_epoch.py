from contextlib import contextmanager
from types import SimpleNamespace
import unittest

from ember.bindings.owner_validation import owner_validation_batch, shared_owner_check, prepared_descriptor
from experiments.current_preparation_epoch import allocation_preparation_batch


class Owner:
    scope = 'scope'
    def __init__(self):
        self.calls = 0
        self.live = True

    @shared_owner_check
    def require_live(self, scope=None):
        self.calls += 1
        if not self.live or scope not in (None, self.scope):
            raise ValueError('stale owner')


class PreparationEpochTest(unittest.TestCase):
    def test_structure_digest_is_shared_only_within_immutable_phase(self):
        from ember.research.representative_graph_source import RepresentativeGraphStructure, StructureNode
        import ember.research.representative_graph_source as module
        from unittest.mock import patch
        graph=RepresentativeGraphStructure('a'*64,(StructureNode(0,0),),(),b'')
        with patch.object(module.json,'dumps',wraps=module.json.dumps) as encode:
            with owner_validation_batch():
                before=graph.structural_sha256
                self.assertEqual(before,graph.structural_sha256)
                self.assertEqual(encode.call_count,1)
            object.__setattr__(graph,'common_attributes',b'new')
            with owner_validation_batch():
                self.assertNotEqual(before,graph.structural_sha256)
            self.assertEqual(encode.call_count,2)

    def test_checks_are_shared_only_within_explicit_phase(self):
        owner = Owner()
        with owner_validation_batch():
            owner.require_live()
            with owner_validation_batch():
                owner.require_live('scope')
            self.assertEqual(owner.calls, 1)
            with self.assertRaises(ValueError):
                owner.require_live('foreign')
        owner.live = False
        with owner_validation_batch(), self.assertRaises(ValueError):
            owner.require_live()
        owner.live = True
        owner.require_live()
        owner.require_live()
        self.assertEqual(owner.calls, 5)

    def test_failed_check_is_not_cached(self):
        owner = Owner()
        owner.live = False
        with owner_validation_batch():
            for _ in range(2):
                with self.assertRaises(ValueError): owner.require_live()
        self.assertEqual(owner.calls, 2)

    def test_allocation_boundary_is_restored_and_flushed_once(self):
        events = []
        @contextmanager
        def original():
            events.append('suspend')
            try:
                yield
                events.append('collect-and-empty-cache')
            finally:
                events.append('resume')
        runtime = SimpleNamespace(allocation_region_suspended=original)
        with allocation_preparation_batch(runtime):
            for _ in range(7):
                with runtime.allocation_region_suspended(): events.append('lower')
            self.assertEqual(events.count('resume'), 0)
        self.assertIs(runtime.allocation_region_suspended, original)
        self.assertEqual(events.count('collect-and-empty-cache'), 1)
        self.assertEqual(events[-1], 'resume')
        with self.assertRaises(RuntimeError):
            with allocation_preparation_batch(runtime): raise RuntimeError('failed provider')
        self.assertIs(runtime.allocation_region_suspended, original)
        self.assertEqual(events[-1], 'resume')


if __name__ == '__main__': unittest.main()
