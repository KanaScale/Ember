"""Current attention/merge ownership uses only representative semantic IDs."""
import json
from pathlib import Path
import unittest

from experiments.graph63_current_attention_lowering import attention_merge_pairs


SOURCE = (Path(__file__).resolve().parents[1] /
          'experiments/results/h20-2026-11-30-graph63-attention-packet/semantic-recipes.json')


class AttentionMergePairsTest(unittest.TestCase):
    def test_exact_layer_pairs_and_reject_duplicate(self):
        data = SOURCE.read_bytes()
        pairs = attention_merge_pairs(data)
        self.assertEqual(len(pairs), 64)
        self.assertEqual([layer for layer, _, _ in pairs], list(range(64)))
        self.assertEqual(len({node for _, a, b in pairs for node in (a, b)}), 128)
        changed = json.loads(data)
        attention = next(row for row in changed['calls'] if row['family'] == 'attention')
        attention['call_metadata']['layer_id'] = 1
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            attention_merge_pairs(json.dumps(changed).encode())


if __name__ == '__main__':
    unittest.main()
