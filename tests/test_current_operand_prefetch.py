import unittest
import json
import hashlib
from types import SimpleNamespace as N
from concurrent.futures import Future
from unittest.mock import patch

from ember.bindings.gemm_calls import GemmCall, MatrixView, OperatorCall
from ember.resources.mapped_ranges import MappedRangeIndex
from experiments.current_operand_prefetch import (
    prepare_operands, OperandPrefetch, require_same_storage,
    deferred_view, materialize_operands, compile_operand_program,
)


class OperandPreparationTests(unittest.TestCase):
    def inputs(self):
        views = (MatrixView('graph-arena', 0, (2, 3), (3, 1)),
                 MatrixView('weight:w', 0, (3, 4), (4, 1)),
                 MatrixView('graph-arena', 128, (2, 4), (4, 1)))
        call = GemmCall(*views)
        row = {'nodes': [0], 'call': {'operator': 'aten.mm'}}
        snapshot = N(index=62, structure=N(structural_sha256='structure'),
                     operator_source=({}, {'calls': [row]}, (call,)))
        resources = {name: dict(address=address, nbytes=256, rank=2,
                     generation='startup-operands') for name, address in
                     [('graph-arena', 4096), ('weight:w', 8192)]}
        return snapshot, resources, call

    def test_prepared_addresses_equal_current_call_resolution(self):
        snapshot, resources, call = self.inputs()
        borrowed = []
        def borrow(address, shape, stride, device, dtype):
            value = (address, tuple(shape), tuple(stride), device, dtype)
            borrowed.append(value)
            return value
        result = prepare_operands(snapshot, resources, 2, MappedRangeIndex([(0, 256)]),
                                  borrow, lambda c: self.fail('GEMM does not resolve a custom op'), 2)
        self.assertEqual(tuple(v[0] for v in result.borrowed[0]),
                         call.resolve(resources, 2, 'startup-operands'))
        self.assertEqual(result.interfaces, (None,))
        self.assertEqual(result.invocations, (None,))

    def test_unmapped_operand_rejected_before_tensor_descriptor_creation(self):
        snapshot, resources, _ = self.inputs()
        with self.assertRaisesRegex(ValueError, 'unmapped'):
            prepare_operands(snapshot, resources, 2, MappedRangeIndex([(0, 8)]),
                             lambda *a: self.fail('must validate first'), None, 2)

    def test_deferred_views_materialize_to_identical_addresses(self):
        snapshot, resources, call = self.inputs()
        prepared = prepare_operands(snapshot, resources, 2, MappedRangeIndex([(0, 256)]),
                                    deferred_view, None, 2)
        made = materialize_operands(prepared, lambda address, *args: ('tensor', address))
        self.assertEqual(tuple(t[1] for t in made.borrowed[0]),
                         call.resolve(resources, 2, 'startup-operands'))

    def test_early_compilation_matches_dynamic_preparation_and_checks_capacity(self):
        snapshot, resources, _ = self.inputs()
        mapped = MappedRangeIndex([(0, 256)])
        expected = prepare_operands(snapshot, resources, 2, mapped, deferred_view, None, 2)
        snapshot.operand_program = compile_operand_program(snapshot.operator_source, mapped)
        actual = prepare_operands(snapshot, resources, 2, mapped, deferred_view, None, 2)
        self.assertEqual(expected.calls, actual.calls)
        self.assertEqual(expected.borrowed, actual.borrowed)
        self.assertEqual(expected.invocations, actual.invocations)
        resources['weight:w']['nbytes'] = 1
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            prepare_operands(snapshot, resources, 2, mapped, deferred_view, None, 2)

    def test_compiled_nested_invocation_keeps_current_tensor_identity(self):
        snapshot, resources, gemm = self.inputs()
        call = OperatorCall('sglang.apply_rope_inplace.default', 'fixed-schema',
            gemm.views, ({'tensor': 1}, [None, {'tensor': 0}], 4), {'out': {'tensor': 2}})
        row = {'nodes': [0], 'call': {'operator': call.operator}}
        snapshot.operator_source = ({}, {'calls': [row]}, (call,))
        snapshot.operand_program = compile_operand_program(snapshot.operator_source,
                                                           MappedRangeIndex([(0, 256)]))
        function = object()
        prepared = prepare_operands(snapshot, resources, 2, None, None, lambda c: function, 2)
        made = materialize_operands(prepared, lambda *args: object())
        args, kwargs = made.invocations[0]
        self.assertIs(made.interfaces[0], function)
        self.assertIs(args[0], made.borrowed[0][1])
        self.assertIs(args[1][1], made.borrowed[0][0])
        self.assertIs(kwargs['out'], made.borrowed[0][2])

    def test_replacement_storage_rejected_even_with_same_address(self):
        tensor = object()
        before = (('w', tensor, 1, 4096, 256, (2, 2), (2, 1), 'bf16', 'cuda:2'),)
        require_same_storage(before, before)
        after = (('w', object(), *before[0][2:]),)
        with self.assertRaisesRegex(ValueError, 'weight storage changed'):
            require_same_storage(before, after)
        after = (('w', tensor, 2, *before[0][3:]),)
        with self.assertRaises(ValueError): require_same_storage(before, after)

    def test_no_consumption_before_materialization_or_wrong_order(self):
        queue = OperandPrefetch.__new__(OperandPrefetch)
        queue.ready = False
        with self.assertRaisesRegex(ValueError, 'scope/order'):
            queue.take(62, None, None, None, None)
        queue.ready = True; queue.model = object(); queue.scope = object(); queue.arena = object()
        queue.indices = (62,); queue.position = 0
        with self.assertRaisesRegex(ValueError, 'scope/order'):
            queue.take(63, queue.model, queue.scope, queue.arena, None)

    def test_worker_failure_propagates_without_publishing_operands(self):
        queue = OperandPrefetch.__new__(OperandPrefetch)
        queue.ready = True; queue.model = object(); queue.scope = object()
        queue.arena = N(lease=N(require_live=lambda scope: None))
        queue.indices = (62,); queue.position = 0; queue.metrics = {'wait_seconds': 0}
        future = Future(); future.set_exception(ValueError('bad source'))
        queue.pending = {62: future}
        with self.assertRaisesRegex(ValueError, 'bad source'):
            queue.take(62, queue.model, queue.scope, queue.arena, None)
        self.assertEqual(queue.position, 0)

    def test_worker_creates_tensor_views_only_after_arena_admission(self):
        snapshot, _, _ = self.inputs()
        layout = json.dumps({'live_ranges': [[0, 256]]}).encode()
        from ember.research.graph63_activation_layout import REGION_BASE, REGION_BYTES
        storage = N(_cdata=7, data_ptr=lambda: 8192, nbytes=lambda: 256)
        tensor = N(untyped_storage=lambda: storage, shape=(3, 4), stride=lambda: (4, 1),
                   dtype='torch.bfloat16', device='cuda:0')
        model = N(named_parameters=lambda: iter([('w', tensor)]))
        scope = N(device=0)
        arena = N(ranges=((0, 256),), lease=N(region_base=REGION_BASE,
            region_nbytes=REGION_BYTES, require_live=lambda scope: None))
        source = Future(); source.set_result(snapshot)
        calls = []
        def borrow(address, *args):
            calls.append(address)
            return ('tensor', address)
        adapter = N(borrow_tensor=borrow)
        torch = N(cuda=N(current_device=lambda: 0, set_device=lambda d: None))
        with patch('experiments.current_operand_prefetch.LAYOUT_SHA256', hashlib.sha256(layout).hexdigest()):
            queue = OperandPrefetch(model, N(indices=(62,), pending={62: source}), layout, adapter, torch)
        try:
            queue.descriptions[62].result(timeout=5)
            self.assertEqual(calls, [])
            queue.admit(model, scope, arena)
            result = queue.take(62, model, scope, arena, snapshot.structure)
            self.assertEqual(calls, [REGION_BASE, 8192, REGION_BASE+128])
            self.assertEqual(result.borrowed[0][0], ('tensor', REGION_BASE))
        finally:
            queue.close()
