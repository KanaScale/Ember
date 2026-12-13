"""Static source ownership gate for current graph-63 operator lowering."""
import json
import hashlib
from pathlib import Path
import unittest
from types import SimpleNamespace

from ember.bindings.binding_identity import BindingScope
from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.kernel_registry import KernelRegistry
from experiments.graph63_current_operator_lowering import (
    CurrentOperatorCapture, register_current_capture_records,
    register_current_operator_capture,
    validate_graph63_source_coverage,
    prepare_current_source_coverage,
)


ROOT = Path(__file__).resolve().parents[1]
OPERATOR = ROOT / 'experiments/results/h20-2026-11-30-s1-single-bucket-oracle/ember-gemm-calls-63.json'
SUPPLEMENTAL = ROOT / 'experiments/results/h20-2026-11-30-graph63-attention-packet/semantic-recipes.json'


class Graph63CurrentOperatorLoweringTest(unittest.TestCase):
    def test_qualified_artifact_replaces_only_nested_identity_roundtrip(self):
        operator,supplemental=OPERATOR.read_bytes(),SUPPLEMENTAL.read_bytes()
        kwargs=dict(graph_index=63,graph_nodes=1095,operator_nodes=705)
        old=prepare_current_source_coverage(operator,supplemental,**kwargs)
        sha=hashlib.sha256(operator).hexdigest()
        new=prepare_current_source_coverage(operator,supplemental,**kwargs,qualified_operator_sha256=sha)
        self.assertEqual(old,new)
        with self.assertRaisesRegex(ValueError,'artifact identity'):
            prepare_current_source_coverage(operator+b' ',supplemental,**kwargs,qualified_operator_sha256=sha)

    def test_complete_representative_ownership_and_overlap_rejection(self):
        operator = OPERATOR.read_bytes()
        supplemental = SUPPLEMENTAL.read_bytes()
        result = validate_graph63_source_coverage(operator, supplemental)
        self.assertEqual((result['operator_calls'], result['operator_nodes'],
                          result['supplemental_nodes']), (513, 705, 390))
        changed = json.loads(supplemental)
        changed['calls'][0]['node_id'] = changed['calls'][1]['node_id']
        with self.assertRaisesRegex(ValueError, 'gap or overlap'):
            validate_graph63_source_coverage(
                operator, json.dumps(changed).encode())

    def test_registers_live_current_function_records_and_detects_mutation(self):
        scope = BindingScope(1, 4, 'tp4', 'epoch-1', 1, 'ctx', 'graph63')
        graph = SimpleNamespace(raw_cuda_graph=lambda: 0x1234)
        lease = SimpleNamespace(require_live=lambda s: scope.require_same(s))
        arena = SimpleNamespace(lease=lease)
        binary = b'current-cubin-image'
        identity = identify_current_binary(binary)
        records = tuple(dict(
            node_id=i, native_node_handle=0x2000 + i,
            function_name='current_kernel', function_handle=0x3000,
            binary_handle=0x4000, library_kernel=False,
            binary_sha256=identity.sha256,
            binary_hash=identity.foundry_crc64, binary_bytes=binary,
            geometry=[1, 1, 1, 1, 1, 1, 0],
            function_attributes=[0] * 6,
            arguments=[{'offset': 0, 'size': 8, 'bytes': (i + 1).to_bytes(8, 'little')}],
            extra=b'') for i in range(705))
        capture = CurrentOperatorCapture(scope, arena, graph, object(), (),
                                         object(), records, 0.1, 0x1234)
        registry = KernelRegistry(scope)
        nodes = register_current_operator_capture(capture, registry)
        self.assertEqual(len(nodes), 705)
        self.assertEqual(nodes[0].current_arguments, ((1).to_bytes(8, 'little'),))
        other = register_current_capture_records(
            capture, registry, expected_nodes=705, source='operator', graph_index=62)
        self.assertNotEqual(nodes[0].requirement.key, other[0].requirement.key)
        self.assertIsNotNone(registry.resolve(other[0].requirement))
        records[0]['function_handle'] = 0x3001
        with self.assertRaisesRegex(ValueError, 'parameters changed'):
            nodes[0].capture_owner.require_live(scope)

    def test_explicit_jit_descriptor_state_is_held_by_model(self):
        scope = BindingScope(1, 4, 'tp4', 'epoch-1', 1, 'ctx', 'graph63')
        graph = SimpleNamespace(raw_cuda_graph=lambda: 0x1234)
        lease = SimpleNamespace(require_live=lambda s: scope.require_same(s))
        model = SimpleNamespace()
        state = dict(scope=scope, modules={'qknorm': object()})
        model._ember_explicit_qknorm = state
        capture = CurrentOperatorCapture(scope, SimpleNamespace(lease=lease),
            graph, object(), (), model, ({'node_id': 1},), 0.1, 0x1234, 1)
        capture.descriptor_state = state
        capture.require_live()
        model._ember_explicit_qknorm = dict(state)
        with self.assertRaisesRegex(ValueError, 'descriptor owner changed'):
            capture.require_live()


if __name__ == '__main__':
    unittest.main()
