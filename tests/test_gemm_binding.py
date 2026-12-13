import copy
import struct
import unittest

from ember.research.direct_template import container, sections
from ember.research.gemm_binding import erase_arguments, parse_call, replace_arguments, require_mapped
from ember.bindings.gemm_calls import CopyCall, GemmCall, MatrixView, OperatorCall, TensorView


class GemmBindingTests(unittest.TestCase):
    def test_operator_tree_is_explicit_and_uses_current_operands(self):
        view=TensorView('weight:norm',0,(128,),(1,))
        call=OperatorCall('sglang.fused_inplace_qknorm.default','qualified schema',(view,),
            ({'tensor':0},[16,2],1e-6),{'optional':None})
        restored=parse_call(call.document())
        owner=object()
        args,kwargs=restored.invocation([owner])
        self.assertIs(args[0],owner)
        self.assertEqual(args[1:],([16,2],1e-6))
        self.assertEqual(kwargs,{'optional':None})
        bad=call.document();bad['call']['arguments'][0]['tensor']=3
        with self.assertRaises(ValueError): parse_call(bad)

    def test_strided_copy_semantics(self):
        call=CopyCall(TensorView('graph-arena',0,(39,16,128),(2560,128,1)),
                      TensorView('graph-arena',300000,(39,16,128),(2048,128,1)))
        self.assertEqual(parse_call(call.document()),call)
        self.assertEqual(call.source.bytes_required,2*(38*2560+2048))
        with self.assertRaises(ValueError):
            CopyCall(call.source,TensorView('graph-arena',0,(39,16,128),(2048,128,1),'float32')).validate()

    def test_recipe_identity_and_mapping_holes(self):
        view=MatrixView('graph-arena',16,(2,4),(4,1))
        call=GemmCall(view,MatrixView('weight',0,(4,4),(1,4)),view)
        doc=call.document()
        self.assertEqual(parse_call(doc),call)
        doc['call']['left']['offset']=18
        with self.assertRaisesRegex(ValueError,'identity'):
            parse_call(doc)
        require_mapped(view,[(0,24),(24,8)])
        with self.assertRaisesRegex(ValueError,'unmapped'):
            require_mapped(view,[(0,23),(24,8)])

    def fixture(self):
        nodes=bytearray(168*2)
        struct.pack_into('<IIII',nodes,128,0,1,0xffffffff,0)
        struct.pack_into('<IIII',nodes,168+128,8,1,0,4)
        shared=container({1:bytes(nodes),3:struct.pack('<IIII',0,4,0,4)})
        bound=container({4:b'old!unrelated',5:b'old?tail',9:b'outputs',12:b'identities'})
        ref=dict(function_name='test',geometry=[1,1,1,32,1,1,0],cluster=[0,0,0])
        generated={**ref,'arguments':[dict(bytes=b'new!',size=4,offset=0)],'extra':b''}
        return shared,bound,ref,generated

    def test_only_owned_argument_bytes_change(self):
        common,bound,ref,generated=self.fixture()
        out=sections(replace_arguments(common,bound,[(0,ref,generated)]))
        original=sections(bound)
        self.assertEqual(out[4],b'new!unrelated')
        self.assertEqual({k:v for k,v in out.items() if k!=4},
                         {k:v for k,v in original.items() if k!=4})
        extra={**ref,'arguments':[dict(size=4,offset=0)],'extra':b'new?'}
        out=sections(replace_arguments(common,bound,[(1,ref,extra)]))
        self.assertEqual(out[5],b'new?tail')
        self.assertEqual(out[4],original[4])

    def test_erasure_removes_old_operator_arguments_only(self):
        common,bound,_,_=self.fixture()
        out=sections(erase_arguments(common,bound,[0,1]))
        self.assertEqual(out[4],bytes(4)+b'unrelated')
        self.assertEqual(out[5],bytes(4)+b'tail')
        self.assertEqual(out[12],sections(bound)[12])

    def test_reject_incompatible_library_decision_and_duplicate(self):
        common,bound,ref,generated=self.fixture()
        for field,value in [('function_name','other'),('geometry',[2]*7),('cluster',[2,1,1]),('extra',b'new')]:
            candidate=copy.deepcopy(generated);candidate[field]=value
            with self.assertRaises(ValueError):
                replace_arguments(common,bound,[(0,ref,candidate)])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            replace_arguments(common,bound,[(0,ref,generated)]*2)


if __name__=='__main__': unittest.main()
