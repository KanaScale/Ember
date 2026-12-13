from dataclasses import replace
import json
import unittest

from ember.research.graph_template import Argument, DistributedGraphPlan, Edge, Field, GraphTemplate, KernelSpec, RankBinding, Resource, bind
from experiments.rank_template_program import program


class GraphTemplateTest(unittest.TestCase):
    def setUp(self):
        self.template = program('a' * 64)

    def binding(self, rank):
        resources = {name: Resource(0x10000 * (rank + 1) + 4096 * i, 1024, owner, 'tp', 'new-process')
                     for i, (name, owner) in enumerate([('peer.0', 0), ('peer.1', 1),
                                                        ('temporary', rank), ('output', rank)])}
        return RankBinding(rank, 2, 'tp', 'new-process', self.template.compatibility,
                           resources, {'scale': rank + 1},
                           {k.name: k.variants[rank] for k in self.template.kernels})

    def test_same_template_resolves_different_rank_resources_without_capture(self):
        graphs = [bind(self.template, self.binding(rank)) for rank in range(2)]
        self.assertEqual(graphs[0].template_identity, graphs[1].template_identity)
        self.assertNotEqual(graphs[0].nodes[0].arguments[0], graphs[1].nodes[0].arguments[0])
        self.assertEqual(graphs[1].nodes[1].arguments[2], (2).to_bytes(4, 'little'))
        DistributedGraphPlan(self.template, 'tp', 'new-process').validate_ready(graphs)

    def test_portable_template_round_trip_and_tampering(self):
        data = json.loads(json.dumps(self.template.to_dict()))
        self.assertEqual(GraphTemplate.from_dict(data), self.template)
        data['template']['edges'][0]['from_port'] = 1
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            GraphTemplate.from_dict(data)

    def test_explicit_rank_kernel_variants_are_supported(self):
        original = self.template.kernels[0]
        second = replace(original.variants[1], binary_sha256='b' * 64, symbol='peer_sum_rank1')
        changed = replace(original, variants=(original.variants[0], second))
        template = replace(self.template, kernels=(changed, *self.template.kernels[1:]))
        binding = self.binding(1)
        bound = bind(template, replace(binding, kernels={**binding.kernels, 'peer_sum': second}))
        self.assertEqual(bound.nodes[0].variant, second)
        with self.assertRaisesRegex(ValueError, 'variant mismatch'):
            bind(template, binding)

    def test_packed_argument_is_built_from_declared_fields(self):
        argument = Argument(16, (Field(0, 8, 'resource', 'temporary', extent=16),
                                 Field(8, 4, 'scalar', 'scale'), Field(12, 4, 'padding')))
        original = self.template.kernels[0]
        abi = KernelSpec(original.name, (argument,), ()).abi_sha256
        spec = replace(original, arguments=(argument,),
                       variants=tuple(replace(v, abi_sha256=abi) for v in original.variants))
        template = replace(self.template, kernels=(spec, *self.template.kernels[1:]))
        binding = self.binding(1)
        binding = replace(binding, kernels={**binding.kernels, 'peer_sum': spec.variants[1]})
        packed = bind(template, binding).nodes[0].arguments[0]
        self.assertEqual(packed, binding.resources['temporary'].address.to_bytes(8, 'little')
                         + (2).to_bytes(4, 'little') + bytes(4))

    def test_wrong_owner_stale_generation_and_out_of_bounds_are_rejected(self):
        binding = self.binding(1)
        resource = binding.resources['peer.0']
        for changed in (replace(resource, owner=1), replace(resource, generation='old-process'),
                        replace(resource, group='other'), replace(resource, nbytes=1023),
                        replace(resource, address=2**64 - 1)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                bind(self.template, replace(binding, resources={**binding.resources, 'peer.0': changed}))

    def test_wrong_rank_kernel_or_runtime_is_rejected(self):
        binding = self.binding(0)
        kernel = binding.kernels['peer_sum']
        for changed in (replace(binding, rank=2), replace(binding, compatibility='old'),
                        replace(binding, kernels={}),
                        replace(binding, kernels={**binding.kernels, 'peer_sum': replace(kernel, binary_sha256='b' * 64)}),
                        replace(binding, kernels={**binding.kernels, 'peer_sum': replace(kernel, abi_sha256='wrong')})):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                bind(self.template, changed)

    def test_unknown_abi_bytes_and_scalar_overflow_are_rejected(self):
        for argument in (Argument(8, (Field(0, 4, 'constant', 0),)),
                         Argument(8, (Field(0, 8, 'opaque', 'archive'),)),
                         Argument(8, (Field(0, 8, 'constant', 0), Field(4, 4, 'constant', 0)))):
            with self.subTest(argument=argument), self.assertRaises(ValueError):
                argument.validate()
        for scalar in (2**32, -1, True):
            with self.subTest(scalar=scalar), self.assertRaises(ValueError):
                bind(self.template, replace(self.binding(0), scalars={'scale': scalar}))

    def test_full_dependency_metadata_affects_identity_and_cycles_fail(self):
        pdl = replace(self.template, edges=(Edge(0, 1, 1, 0, 1),))
        pdl.validate()
        self.assertNotEqual(pdl.identity, self.template.identity)
        for edges in ((Edge(0, 1), Edge(1, 0)), (Edge(0, 99),)):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                replace(self.template, edges=edges).validate()

    def test_group_gate_rejects_missing_duplicate_or_mixed_templates(self):
        graphs = [bind(self.template, self.binding(rank)) for rank in range(2)]
        plan = DistributedGraphPlan(self.template, 'tp', 'new-process')
        for group in (graphs[:1], [graphs[0], graphs[0]],
                      [graphs[0], replace(graphs[1], template_identity='other')],
                      [graphs[0], replace(graphs[1], edges=(Edge(0, 1, 1, 0, 1),))],
                      [graphs[0], replace(graphs[1], collective_sequence=('other-collective',))]):
            with self.subTest(group=group), self.assertRaises(ValueError):
                plan.validate_ready(group)


if __name__ == '__main__':
    unittest.main()
