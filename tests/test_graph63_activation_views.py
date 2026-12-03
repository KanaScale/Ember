"""Check that representative tensor views agree with actual graph ABI bytes."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.build_graph63_activation_views import build


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / 'experiments/results/h20-2026-11-30-graph63-norm-forward'
LAYOUT = ROOT / 'experiments/results/local-2026-11-30-graph63-semantic-recipe/shared-region-layout.json'


class Graph63ActivationViewTest(unittest.TestCase):
    def documents(self):
        return [json.loads(path.read_text()) for path in (
            LIVE / 'graph_63_FULL_t1_r1_UX_pcN.json',
            LIVE / 'ember-missing-calls-63.json',
            LIVE / 'semantic-recipes.json',
            LIVE / 'ember-model-resources.json', LAYOUT)]

    def test_all_live_norm_and_attention_views(self):
        rows = build(*self.documents())['calls']
        self.assertEqual(len(rows), 193)
        self.assertEqual({r['layer_id'] for r in rows if r['family'] == 'attention'},
                         set(range(64)))

    def test_trace_address_tampering_is_rejected_by_graph_abi(self):
        documents = self.documents()
        corrupt = deepcopy(documents)
        call = next(c for c in corrupt[1]['calls'] if c['scope'] == 'norm')
        call['inputs'][0]['address_observation_only'] += 2
        with self.assertRaisesRegex(ValueError, 'ABI disagrees'):
            build(*corrupt)


if __name__ == '__main__':
    unittest.main()
