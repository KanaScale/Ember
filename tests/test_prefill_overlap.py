from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

from ember.execution.prefill_overlap import PrefillOverlap
from ember.distributed.config import ParallelConfig


class PrefillOverlapTests(unittest.TestCase):
    def test_prefill_waits_pre_decode_boundary_and_joins_before_storage_reuse(self):
        operations = []
        def stream(name):
            return SimpleNamespace(wait_event=lambda event:operations.append((name,'wait',event.name)))
        def event(name):
            return SimpleNamespace(name=name,record=lambda stream:operations.append((name,'record',stream)))
        owner = object.__new__(PrefillOverlap)
        owner.compute, owner.stream = stream('compute'), stream('prefill')
        owner.ready, owner.done = event('ready'), event('done')
        owner.armed = False
        namespace = {'output_buffer':'decode'}
        owner.bindings = [(namespace,'output_buffer','decode','prefill')]
        owner.collective = SimpleNamespace(prefill_scope=nullcontext)
        owner.arm()
        operations.append('launch-decode')
        with owner.execution_scope():
            self.assertEqual(namespace['output_buffer'],'prefill')
            operations.append('launch-prefill')
        self.assertEqual(namespace['output_buffer'],'decode')
        self.assertFalse(owner.armed)
        self.assertEqual(sum(isinstance(v,tuple) and v[:2]==('ready','record') for v in operations),1)
        self.assertLess(operations.index('launch-decode'),operations.index('launch-prefill'))
        self.assertEqual(operations[-1],('compute','wait','done'))
        with self.assertRaisesRegex(RuntimeError,'forward'),owner.execution_scope():
            raise RuntimeError('forward')
        self.assertEqual(namespace['output_buffer'],'decode')
        self.assertFalse(owner.armed)

    def test_only_qualified_private_storage_layout_is_enabled(self):
        base=ParallelConfig('model',world_size=4,decode_fastpath=True,operator_resources=True)
        self.assertNotIn('prefill_decode_overlap',base.compatibility())
        enabled=replace(base,prefill_decode_overlap=True)
        self.assertTrue(enabled.compatibility()['prefill_decode_overlap'])
        self.assertTrue(replace(enabled,world_size=2).compatibility()['prefill_decode_overlap'])
        for values in ({'world_size':3},{'operator_resources':False},{'prefill_chunk_size':0}):
            with self.assertRaises(ValueError):replace(enabled,**values)


if __name__=='__main__':unittest.main()
