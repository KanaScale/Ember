from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import torch
from ember.tp_collective import TPCollective
from ember.execution_plan import PrefillExecutionPlan
from ember.scheduler import ChunkPlan


def collective():
    c = object.__new__(TPCollective)
    c.prefill_borrow_reduce_output = True
    c.borrow_reduce_output = False
    c.fastpath = False
    c.push = None
    c.buffer = torch.zeros(64)
    c._reduce = lambda value:value.mul_(4)
    return c


class PrefillBorrowTests(unittest.TestCase):
    def test_only_row_outputs_alias_and_decode_policy_is_restored(self):
        c = collective()
        x = torch.arange(12).float().view(3,4)
        weight = torch.ones(5,4)
        expected = c.linear_reduce(x,weight)
        with c.prefill_scope():
            embedding = c.all_reduce(torch.ones(3,5))
            row = c.linear_reduce(x,weight)
            self.assertEqual(row.data_ptr(),c.buffer.data_ptr())
            self.assertNotEqual(embedding.data_ptr(),c.buffer.data_ptr())
            torch.testing.assert_close(row,expected,rtol=0,atol=0)
            embedding.add_(row)
            row.copy_(embedding/8)
            consumed = row @ torch.ones(5,4)
            c.buffer.fill_(999)
            torch.testing.assert_close(consumed,((4+expected)/8) @ torch.ones(5,4))
        self.assertFalse(c.borrow_reduce_output)
        self.assertNotEqual(c.linear_reduce(x,weight).data_ptr(),c.buffer.data_ptr())
        with self.assertRaisesRegex(RuntimeError,'model'):
            with c.prefill_scope():raise RuntimeError('model')
        self.assertFalse(c.borrow_reduce_output)

    def test_both_prefill_entry_points_enter_scope_and_restore_it(self):
        c = collective()
        def forward(*args,**kwargs):
            self.assertTrue(c.borrow_reduce_output)
            return torch.tensor([3])
        model = SimpleNamespace(prefill_chunk=forward,prefill_batch=forward)
        cache = SimpleNamespace(key=torch.zeros(1))
        config = SimpleNamespace(prefill_chunk_size=8,attention='torch',decode_fastpath=True)
        step = SimpleNamespace(prefill_inputs=lambda *a,**k:(torch.tensor([1]),)*5)
        plan = PrefillExecutionPlan(model,cache,None,config,0,step_resources=step,collective=c)
        chunk = ChunkPlan('r',0,(1,),(0,),(),True)
        with patch('torch.cuda.stream',return_value=nullcontext()):
            plan(chunk,(0,));self.assertFalse(c.borrow_reduce_output)
            plan.batch((chunk,),((0,),));self.assertFalse(c.borrow_reduce_output)

    def test_lifetime_contract_is_registered_with_existing_storage(self):
        c = collective()
        c.gather_buffer = c.gather_handle = c.handle = None
        c.group = object()
        c.pointers = lambda:{}
        resources = Mock()
        c.register_resources(resources)
        name,description = resources.contract.call_args.args
        self.assertEqual(name,'prefill_row_output')
        self.assertEqual(description['storage'],'tp:buffer')
        self.assertEqual(description['embedding_output'],'independent-copy')
        self.assertEqual(description['decode_policy'],'unchanged')
        self.assertEqual(description['content_lifetime'],'until-next-collective')


if __name__=='__main__':unittest.main()
