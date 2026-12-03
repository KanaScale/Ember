"""Representative graph contributes norm pointer roles and offsets only."""
from pathlib import Path
import unittest

from experiments.graph63_representative_norm_source import extract_norm_offsets


ROOT = Path(__file__).resolve().parents[1] / 'experiments/results'
GRAPH = ROOT / 'h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph'
RECIPE = ROOT / 'h20-2026-11-30-graph63-norm-forward/semantic-recipes.json'
LAYOUT = ROOT / 'local-2026-11-30-graph63-semantic-recipe/shared-region-layout.json'


class NormSourceTest(unittest.TestCase):
    def test_129_norm_views_have_current_resolvable_offsets(self):
        result = extract_norm_offsets(GRAPH, RECIPE.read_bytes(), LAYOUT.read_bytes())
        self.assertEqual(len(result['calls']), 129)
        self.assertEqual(result['calls'][0]['weight_name'],
                         'model.layers.0.input_layernorm.weight')
        self.assertEqual(result['calls'][-1]['weight_name'], 'model.norm.weight')
        self.assertEqual({row['input_offset'] for row in result['calls']},
                         {61968548864, 61968559104})
        self.assertFalse(any('address_observation_only' in row for row in result['calls']))


if __name__ == '__main__':
    unittest.main()
