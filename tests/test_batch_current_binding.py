from dataclasses import replace
from types import SimpleNamespace
import unittest

from ember.research.batch_current_binding import CurrentCaptureBatch, produce_batch_current, check_push_order
from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.representative_graph_source import RepresentativeGraphStructure, StructureNode, StructureEdge
from tests import test_current_v2_sections as fixtures
from ember.research.current_v2_sections import CurrentMemsetNode


class BatchBindingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.CurrentV2SectionsTest()
        self.fixture.setUp()
        self.plan = replace(self.fixture.plan, generators=(), expected_generator_count=0)
        self.reference = self.plan.produce()
        identity = identify_current_binary(self.fixture.kernel.current_binary)
        node = self.plan.structure.nodes[0]
        self.record = dict(node_id=node.id, function_name='current_kernel',
            function_handle=123, library_kernel=False,
            binary_bytes=self.fixture.kernel.current_binary,
            binary_hash=identity.foundry_crc64, binary_sha256=identity.sha256,
            geometry=node.launch, function_attributes=node.function_attributes,
            arguments=[dict(offset=0,size=16,bytes=self.reference.sections[4])],extra=b'')
        self.capture = SimpleNamespace(scope=self.plan.scope, records=(self.record,),
            require_live=self.fixture.function_owner.require_live)

    def tearDown(self):
        self.fixture.tearDown()

    def produce(self, batches=None):
        p=self.plan
        return produce_batch_current(structure=p.structure,scope=p.scope,
            batches=batches if batches is not None else (CurrentCaptureBatch(self.capture,'operator',63),),
            catalog=p.catalog,output=p.output,allocator=p.allocator,events=p.events,
            topology_key=p.topology_key,memsets=p.memsets)

    def test_extra_and_memset_byte_equivalence(self):
        kernel=replace(self.fixture.kernel,packing='extra',parameter_spans=((0,8),(8,8)))
        self.plan=replace(self.plan,kernels=(kernel,))
        expected=self.plan.produce()
        self.record['extra']=expected.sections[5]
        self.record['arguments']=[dict(offset=0,size=8),dict(offset=8,size=8)]
        self.assertEqual(self.produce().to_binary_for_cpu_test(),expected.to_binary_for_cpu_test())
        structure=replace(self.plan.structure,
            nodes=self.plan.structure.nodes+(StructureNode(2,1),),
            edges=self.plan.structure.edges+(StructureEdge(1,2,0,0,0),))
        memset=CurrentMemsetNode(2,'out',4,4,4,1,0,0,self.plan.scope,self.fixture.function_owner)
        self.plan=replace(self.plan,structure=structure,structural_sha256=structure.structural_sha256,memsets=(memset,))
        self.assertEqual(self.produce().to_binary_for_cpu_test(),self.plan.produce().to_binary_for_cpu_test())

    def test_payload_byte_equivalence_and_frozen_record_consumption(self):
        made=self.produce()
        self.assertEqual(made.to_binary_for_cpu_test(),self.reference.to_binary_for_cpu_test())
        payload=made.native_payload()
        self.assertEqual(payload[2][0][4],123)
        self.record['function_handle']=456
        self.record['arguments'][0]['bytes']=bytes(16)
        self.assertEqual(made.native_payload(),payload)
        self.fixture.function_owner.live=False
        with self.assertRaisesRegex(ValueError,'expired'):
            made.native_payload()

    def test_coverage_current_binary_geometry_and_parameter_rejections(self):
        with self.assertRaisesRegex(ValueError,'coverage'):
            self.produce(())
        batch=CurrentCaptureBatch(self.capture,'operator',63)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.produce((batch,batch))
        for key,value in (('binary_hash',2),('geometry',(2,)*7),('function_handle',False)):
            old=self.record[key];self.record[key]=value
            with self.assertRaises(ValueError): self.produce()
            self.record[key]=old
        self.record['arguments'][0]['size']=12
        with self.assertRaisesRegex(ValueError,'parameter bytes'):self.produce()

    def test_push_order_is_reachability_not_node_id_order(self):
        nodes=tuple(StructureNode(i,0) for i in (7,2,11,4,9))
        edges=tuple(StructureEdge(a,b,0,0,0) for a,b in ((7,2),(2,11),(11,4),(4,9)))
        graph=RepresentativeGraphStructure('a'*64,nodes,edges,b'')
        check_push_order(graph,(7,11,9))
        with self.assertRaisesRegex(ValueError,'not ordered'):
            check_push_order(graph,(11,7,9))
        with self.assertRaisesRegex(ValueError,'not ordered'):
            check_push_order(replace(graph,edges=edges[:2]+edges[3:]),(7,11,9))
        with self.assertRaisesRegex(ValueError,'cyclic'):
            check_push_order(replace(graph,edges=edges+(StructureEdge(9,7,0,0,0),)),(7,11,9))

    def test_explicit_owner_allows_current_backend_launch_preserving_dag(self):
        import struct
        self.record['geometry']=(32,2,1,8,1,1,64)
        self.record['function_attributes']=(64,-1,0,0,0,0)
        with self.assertRaises(ValueError):self.produce()
        self.capture.current_launch=True
        made=self.produce()
        self.assertEqual(struct.unpack_from('<7I',made.sections[1],8),self.record['geometry'])
        self.assertEqual(struct.unpack_from('<6i',made.sections[1],52),self.record['function_attributes'])
        self.assertEqual(made.sections[2],self.reference.sections[2])
        self.record['geometry']=(0,2,1,8,1,1,64)
        with self.assertRaises(ValueError):self.produce()



if __name__=='__main__':unittest.main()
