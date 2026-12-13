from dataclasses import replace
import struct
from types import SimpleNamespace
import unittest

from ember.research.offline_abi_program import compile_program, HEADER
from ember.research.representative_graph_source import RepresentativeGraphStructure,StructureNode,StructureEdge


class OfflineAbiProgramTests(unittest.TestCase):
    def setUp(self):
        self.structure=RepresentativeGraphStructure('a'*64,
            (StructureNode(0,0,(32,1,1,1,1,1,0),(0,)*6,bytes(52),(0,0,0)),StructureNode(1,3)),
            (StructureEdge(0,1,0,0,0),),b'')
        self.layout={0:(((0,8),(8,4)),0)}
        self.record=dict(function_name='current_kernel',function_handle=123,library_kernel=False,
            binary_hash=456,binary_sha256='b'*64,geometry=(32,1,1,1,1,1,0),function_attributes=(0,)*6,
            arguments=[dict(offset=0,size=8,bytes=b'address!'),dict(offset=8,size=4,bytes=b'data')],extra=b'')
        self.owner=SimpleNamespace()

    def test_program_has_no_current_values(self):
        program=compile_program(self.structure,self.layout)
        self.assertNotIn(b'address!',program)
        self.assertNotIn(b'current_kernel',program)
        self.assertEqual(HEADER.unpack_from(program)[3:5],(12,0))

    def test_reject_incomplete_or_overlapping_layout(self):
        for layout in ({},{0:(((0,8),(4,4)),0)},{0:(((0,8),),4)}):
            with self.assertRaises(ValueError):compile_program(self.structure,layout)

    def native(self,program=None,patch=None):
        import ember_abi_program_native as native
        return native.bind(program or compile_program(self.structure,self.layout),
            {0:(self.record,self.owner)},{1:patch if patch is not None else struct.pack('<iI',0,2)})

    def test_native_bytes_and_owned_current_function(self):
        strings,entries,indexes,params,extra,records,count=self.native()
        self.assertEqual(strings,b'current_kernel\0');self.assertEqual(count,1)
        self.assertEqual(params,b'address!data');self.assertEqual(extra,b'')
        self.assertEqual(indexes,struct.pack('<4I',0,8,8,4))
        self.assertEqual(struct.unpack_from('<QII',entries,36),(456,0,14))
        self.assertEqual(entries[176:184],struct.pack('<iI',0,2))
        self.assertIs(records[0][6],self.owner)
        self.record['arguments'][0]['bytes']=b'changed!'
        self.assertEqual(params,b'address!data')

    def test_native_extra_layout_and_padding(self):
        self.layout={0:(((0,8),(12,4)),20)}
        self.record['arguments']=[dict(offset=0,size=8),dict(offset=12,size=4)]
        self.record['extra']=b'address!'+bytes(4)+b'data'+bytes(4)
        result=self.native();self.assertEqual(result[3],b'');self.assertEqual(result[4],self.record['extra'])
        self.record['extra']=b'address!x'+bytes(3)+b'data'+bytes(4)
        with self.assertRaises(ValueError):self.native()

    def test_native_rejects_layout_launch_handle_and_coverage_mismatch(self):
        for key,value in [('geometry',(0,1,1,1,1,1,0)),('function_handle',False),
                          ('library_kernel',1),('extra',b'x'),('function_name','bad\0name')]:
            old=self.record[key];self.record[key]=value
            with self.assertRaises((ValueError,RuntimeError,TypeError)):self.native()
            self.record[key]=old
        self.record['arguments'][0]['bytes']=b'short'
        with self.assertRaises(ValueError):self.native()

    def test_native_rejects_truncated_program_or_patch(self):
        program=compile_program(self.structure,self.layout)
        with self.assertRaises(ValueError):self.native(program[:-1])
        with self.assertRaises(ValueError):self.native(patch=b'x')


if __name__=='__main__': unittest.main()
