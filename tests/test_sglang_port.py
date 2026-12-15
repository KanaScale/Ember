import unittest

from experiments.sglang_port_workers import OrderedParameters, verify_coverage


class PortTests(unittest.TestCase):
    def setUp(self):
        self.schema = [['a', [4, 2], 'torch.bfloat16'], ['b', [1], 'torch.bfloat16']]
        self.ops = [['p', 0, 'a', 8, 2, 4, 4, 0, None], ['p', 8, 'a', 0, 2, 4, 4, 0, None],
                    ['p', 16, 'b', 0, 1, 2, 2, 0, None]]

    def test_out_of_order_complete(self):
        self.assertEqual(verify_coverage(self.schema, self.ops), 18)

    def test_missing_or_overlapping(self):
        with self.assertRaises(ValueError):
            verify_coverage(self.schema, self.ops[:2])
        self.ops[0][3] = 6
        with self.assertRaises(ValueError):
            verify_coverage(self.schema, self.ops)

    def test_bind_by_name(self):
        import torch
        m = torch.nn.Module()
        m.b = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        m.a = torch.nn.Parameter(torch.zeros((4, 2), dtype=torch.bfloat16))
        ordered = OrderedParameters(m, self.schema)
        self.assertEqual(list(dict(ordered.named_parameters())), ['a', 'b'])
        self.schema[0][1] = [2, 4]
        with self.assertRaises(ValueError):
            OrderedParameters(m, self.schema)
