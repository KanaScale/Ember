import unittest
from dataclasses import replace, asdict
import hashlib
import json
from ember.bindings.gemm_calls import GemmCall, MatrixView


class GemmCallTests(unittest.TestCase):
    def setUp(self):
        self.call=GemmCall(MatrixView('input',0,(39,5120),(5120,1)),
            MatrixView('weight',0,(5120,2560),(1,5120)),
            MatrixView('output',0,(39,2560),(2560,1)))
        self.resources={v.resource:dict(rank=1,generation='current',address=(i+1)*2**30,
                                        nbytes=v.bytes_required)
            for i,v in enumerate((self.call.left,self.call.right,self.call.output))}

    def test_transposed_weight_uses_storage_extent(self):
        self.assertEqual(self.call.right.bytes_required,5120*2560*2)
        self.assertEqual(self.call.resolve(self.resources,1,'current'),(2**30,2**31,3*2**30))

    def test_reject_stale_rank_extent_and_dimensions(self):
        for rank,generation in [(0,'current'),(1,'old')]:
            with self.assertRaises(ValueError):
                self.call.resolve(self.resources,rank,generation)
        self.resources['weight']['nbytes']-=1
        with self.assertRaises(ValueError):
            self.call.resolve(self.resources,1,'current')
        with self.assertRaises(ValueError):
            replace(self.call,output=replace(self.call.output,shape=(1,2560))).validate()

    def test_recipe_has_no_process_address(self):
        doc=self.call.document()
        self.assertNotIn('address',str(doc))
        self.assertEqual(doc['identity'],self.call.document()['identity'])
        self.assertEqual(doc['call'],asdict(self.call))
        self.assertEqual(doc['identity'],hashlib.sha256(json.dumps(asdict(self.call),sort_keys=True).encode()).hexdigest())


if __name__=='__main__':
    unittest.main()
