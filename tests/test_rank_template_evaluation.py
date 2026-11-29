import unittest

from experiments.evaluate_rank_template import bind, factor


class RankTemplateEvaluationTest(unittest.TestCase):
    def test_rank_kernel_identity_and_opaque_bytes_survive_round_trip(self):
        records = [dict(nodes=[dict(id=0, binary=f'rank{i}', params=['same', hex(100 + i)])],
                        output=dict(device=i), event=None, dependencies=[[0, 1, 1, 0, 1]])
                   for i in range(4)]
        template, bindings = factor(records)
        for record, binding in zip(records, bindings):
            self.assertEqual(bind(template, binding), record)
        self.assertEqual(len(template['slots']), 3)
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            bind(template, bindings[0][:-1])
        invalid = list(bindings[0])
        invalid[0] = 999
        with self.assertRaisesRegex(ValueError, 'type mismatch'):
            bind(template, invalid)

    def test_schema_changes_are_not_silently_factored(self):
        for records in ([{'x': 1}, {'y': 1}], [[1], [1, 2]], [True, 1]):
            with self.subTest(records=records), self.assertRaisesRegex(ValueError, 'incompatible'):
                factor(records)


if __name__ == '__main__':
    unittest.main()
