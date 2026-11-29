import copy
import json
from pathlib import Path
import unittest

from experiments.analyze_vllm_shared_load import analyze


class SharedLoadAnalysisTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'experiments/results/h20-2026-11-29-vllm-execution/shared-graphs.json'
        self.reference = json.loads(path.read_text())
        self.current = copy.deepcopy(self.reference)
        self.current['foundry_active_mode'] = 'load'
        inventory = dict(capture_counter=4, entries=[dict(wrapper_id=1, graph_id=2)])
        self.current['graph_inventory_before'] = inventory
        self.current['graph_inventory_after_rounds'] = [copy.deepcopy(inventory) for _ in range(4)]

    def test_corresponding_branch_reference_is_required(self):
        self.assertTrue(analyze(self.current, self.reference)['all_passed'])
        self.current['requests']['round-1-uncompiled-short']['tokens'][0] += 1
        with self.assertRaisesRegex(ValueError, 'tokens differ'):
            analyze(self.current, self.reference)

    def test_shape_drift_is_rejected_even_when_outputs_match(self):
        self.current['steps'][0]['requests'][0]['scheduled'] += 1
        with self.assertRaisesRegex(ValueError, 'shapes differ'):
            analyze(self.current, self.reference)

    def test_replaced_graph_or_inactive_branch_is_rejected(self):
        self.current['graph_inventory_after_rounds'][1]['entries'][0]['graph_id'] = 3
        with self.assertRaisesRegex(ValueError, 'identities'):
            analyze(self.current, self.reference)
        self.current['graph_inventory_after_rounds'][1] = copy.deepcopy(self.current['graph_inventory_before'])
        self.current['steps'][0]['compile_flags'] = [['model', True]]
        with self.assertRaisesRegex(ValueError, 'branch not active'):
            analyze(self.current, self.reference)


if __name__ == '__main__':
    unittest.main()
