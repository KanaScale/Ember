"""Graph-8 memset provider against the selected real representative structure."""
from dataclasses import replace
from pathlib import Path
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.graph8_current_memsets import prepare_graph8_memsets, prepare_graph8_capture_memsets
import json
from ember.research.representative_graph_source import read_representative_graph


ROOT = Path(__file__).resolve().parents[1] / 'experiments/results/h20-2026-12-01-all-graph-call-trace'


class Owner:
    def __init__(self, scope):
        self.scope = scope
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('owner expired')


class Arena:
    def __init__(self, scope):
        self.scope = scope
        self.calls = []

    def resolve(self, offset, extent):
        self.calls.append((offset, extent))
        return 0x600000000000 + offset


class Graph8CurrentMemsetsTest(unittest.TestCase):
    def test_current_cublas_counter_replaces_archived_offset(self):
        scope = BindingScope(1, 4, 'tp4', 'new', 1, 'ctx', 'graph8')
        structure = read_representative_graph(
            ROOT / 'rank_0/graph_56_FULL_t8_r8_UX_pcN.cugraph', representative_rank=0)
        source = (ROOT / 'graph8-memset-layout.json').read_bytes()
        capture = Owner(scope)
        current_address = 0x7f1000000000
        capture.memset_records = tuple(dict(node_id=r['node_id'], type='MemsetNode',
            params=dict(dst=current_address, elementSize=1, width=4, height=1,
                        pitch=0, value=0)) for r in json.loads(source)['rows'])
        made = prepare_graph8_capture_memsets(source, structure=structure,
                                              scope=scope, capture=capture)
        self.assertEqual(made.address, current_address)
        self.assertIs(made.owner, capture)
        self.assertEqual(len(made.nodes), 64)
        capture.memset_records[0]['params']['dst'] += 4
        with self.assertRaisesRegex(ValueError, 'not shared'):
            prepare_graph8_capture_memsets(source, structure=structure,
                                           scope=scope, capture=capture)

    def test_real_structure_binds_one_current_rank_counter(self):
        scope = BindingScope(1, 4, 'tp4', 'new', 1, 'ctx', 'graph8')
        structure = read_representative_graph(
            ROOT / 'rank_0/graph_56_FULL_t8_r8_UX_pcN.cugraph', representative_rank=0)
        source = (ROOT / 'graph8-memset-layout.json').read_bytes()
        arena, owner = Arena(scope), Owner(scope)
        made = prepare_graph8_memsets(source, structure=structure,
                                      scope=scope, arena=arena, owner=owner)
        self.assertEqual(len(made.nodes), 64)
        self.assertEqual(len(arena.calls), 1)
        self.assertEqual(made.storage.nbytes, 4)
        self.assertEqual(made.address, 0x600000000000 + 61968744448)
        self.assertEqual({node.node_id for node in made.nodes},
                         {node.id for node in structure.nodes if node.kind == 1})
        owner.live = False
        with self.assertRaisesRegex(ValueError, 'expired'):
            prepare_graph8_memsets(source, structure=structure,
                                   scope=scope, arena=arena, owner=owner)
        owner.live = True
        with self.assertRaisesRegex(ValueError, 'unqualified'):
            prepare_graph8_memsets(source + b' ', structure=structure,
                                   scope=scope, arena=arena, owner=owner)
        with self.assertRaisesRegex(ValueError, 'structure changed'):
            prepare_graph8_memsets(source,
                structure=replace(structure, common_attributes=b'changed'),
                scope=scope, arena=arena, owner=owner)


if __name__ == '__main__':
    unittest.main()
