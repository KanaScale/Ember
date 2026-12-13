"""CPU-only lifetime proofs, checked against an independent interval oracle."""
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace
import json
import unittest

from ember.resources.activation_plan import dense_activation_plan
from ember.resources.resource_schema import ResourceSpec, ResourceUse, OperationSpec
from ember.resources.resource_manifest import StorageSpec
from ember.resources.resource_plan import compile_plan, storage_report
from ember.distributed.config import ParallelConfig


def transient(name, size=64, **changes):
    return ResourceSpec(name, 'activation', StorageSpec(name, size, 'float32'),
                        scope='execution', reuse='transient', capability='out', **changes)


def interval_plan(intervals):
    resources = [transient(str(i), (i + 1) * 64) for i in range(len(intervals))]
    operations = []
    for step in range(6):
        uses = []
        for i, (start, end) in enumerate(intervals):
            if step == start:
                uses.append(ResourceUse(str(i), 'discard_write', produces='v'))
            elif step == end:
                uses.append(ResourceUse(str(i), 'read', reads='v'))
        operations.append(OperationSpec(str(step), tuple(uses), after=(str(step-1),) if step else ()))
    return compile_plan(resources, operations, share_transients=True, capabilities=('out',))


class ActivationPlanTests(unittest.TestCase):
    def test_small_lifetimes_against_interval_oracle(self):
        intervals = list(combinations(range(6), 2))
        for selected in combinations(intervals, 3):
            plan = interval_plan(selected)
            slots = {name: slot for name, slot, _ in plan.bindings}
            for a, b in combinations(range(3), 2):
                if slots[str(a)] == slots[str(b)]:
                    first, second = selected[a], selected[b]
                    self.assertTrue(first[1] < second[0] or second[1] < first[0])
            self.assertLessEqual(plan.storage_bytes, sum((i+1)*64 for i in range(3)))

    def test_parallel_branches_must_not_reuse(self):
        resources = [transient('a'), transient('b')]
        ops = [OperationSpec('write'+n, (ResourceUse(n, 'discard_write', produces='v'),)) for n in ('a','b')]
        ops += [OperationSpec('read'+n, (ResourceUse(n, 'read', reads='v'),), after=('write'+n,)) for n in ('a','b')]
        self.assertEqual(len(compile_plan(resources, ops, share_transients=True, capabilities=('out',)).slots), 2)

    def test_all_readers_must_finish_before_next_producer(self):
        def writer(name, after):
            return OperationSpec(name, (ResourceUse(name, 'discard_write', produces='v'),), after=after)
        readers = [OperationSpec(n, (ResourceUse('a', 'read', reads='v'),), after=('a',))
                   for n in ('left', 'right')]
        for after, expected in [(('left',), 2), (('left', 'right'), 1)]:
            ops = (writer('b', after), *readers, writer('a', ()))
            for names in ('ab', 'ba'):
                plan = compile_plan([transient(n) for n in names], ops,
                                    share_transients=True, capabilities=('out',))
                self.assertEqual(len(plan.slots), expected)

    def test_unknown_parent_and_cycle_rejected(self):
        for parent in ('missing', 'child'):
            with self.assertRaises(ValueError):
                compile_plan((), [OperationSpec('child', after=(parent,))])

    def test_capability_owner_and_alias_boundaries(self):
        plan = interval_plan(((0,1),(2,3)))
        self.assertEqual(len(plan.slots), 1)
        self.assertEqual(len(compile_plan(plan.resources, plan.operations, share_transients=True).slots), 2)
        changed = (plan.resources[0], replace(plan.resources[1], owner='other-provider'))
        self.assertEqual(len(compile_plan(changed, plan.operations, share_transients=True, capabilities=('out',)).slots), 2)
        alias = ResourceSpec('view', 'activation', StorageSpec('view', 16, 'float32', alias_of='0'))
        aliased = compile_plan((*plan.resources, alias), plan.operations, share_transients=True, capabilities=('out',))
        self.assertEqual(len(aliased.slots), 2)
        self.assertEqual(storage_report(aliased)['dedicated_bytes'], 192)

    def test_imported_persistent_contents_rejected(self):
        with self.assertRaisesRegex(ValueError, 'local to one execution'):
            compile_plan((transient('a', restore_content='reload'),))
        resource = transient('a')
        with self.assertRaisesRegex(ValueError, 'initialization'):
            compile_plan((resource,), (OperationSpec('read', (ResourceUse('a','read',reads='initial'),)),))

    def test_partial_producer_not_reused(self):
        plan = interval_plan(((0,1),(2,3)))
        ops = list(plan.operations)
        ops[0] = replace(ops[0], uses=(replace(ops[0].uses[0], nbytes=16),))
        ops[1] = replace(ops[1], uses=(replace(ops[1].uses[0], nbytes=16),))
        self.assertEqual(len(compile_plan(plan.resources, ops, share_transients=True, capabilities=('out',)).slots), 2)

    def test_dense_plan_scales_with_peak_not_layer_count(self):
        config = SimpleNamespace(num_hidden_layers=64, num_attention_heads=16,
                                  num_key_value_heads=2, head_dim=128, intermediate_size=6400)
        plan = dense_activation_plan(config, 192, 'bfloat16')
        report = storage_report(plan)
        self.assertEqual(len(plan.slots), 2)
        self.assertEqual(plan.storage_bytes, 192 * (12800 + 6400) * 2)
        self.assertEqual(report['dedicated_bytes'], 64 * 192 * (2560 + 12800 + 6400) * 2)
        self.assertEqual(plan.description(), json.loads(json.dumps(plan.description())))
        self.assertEqual(plan.digest, dense_activation_plan(config, 192, 'bfloat16').digest)

    def test_cumulative_configuration_identity(self):
        base = ParallelConfig('model', world_size=4, decode_fastpath=True, decode_fusion=True,
                        auto_kv_capacity=True, borrow_reduce_output=True)
        candidate = replace(base, activation_arena=True)
        self.assertEqual({k:v for k,v in candidate.compatibility().items() if k != 'activation_arena'},
                         base.compatibility())
        with self.assertRaisesRegex(ValueError, 'packed'):
            ParallelConfig('model', optimized=False, activation_arena=True)


if __name__ == '__main__':
    unittest.main()
