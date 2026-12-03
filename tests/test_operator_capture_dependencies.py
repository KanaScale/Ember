import unittest

from experiments.audit_operator_capture_dependencies import audit_graph


class CaptureInventoryTest(unittest.TestCase):
    def test_counts_are_coverage_not_independence(self):
        graph = dict(nodes=[dict(id=2, type='KernelNode', params={'function_name': 'gemm', 'kernel_source_binary_hash': 42}),
                            dict(id=8, type='EventRecordNode', params={})], output_tensors={})
        trace = dict(calls=[dict(nodes=[0], call={'operator': 'aten.mm'})])
        result = audit_graph(graph, trace)
        self.assertEqual((result['nodes'], result['covered_nodes'], result['uncovered_nodes']), (2, 1, 1))
        self.assertEqual(result['uncovered_by_function'], {'EventRecordNode': 1})
        self.assertEqual(result['kernel_binary_identities'], {'gemm': [42]})
        self.assertEqual(result['missing_kernel_binary_identity'], 0)
        for indices in ([0, 0], [2], [-1], [True]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                audit_graph(graph, dict(calls=[dict(nodes=indices, call={'operator': 'aten.mm'})]))


if __name__ == '__main__':
    unittest.main()
