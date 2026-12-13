from dataclasses import replace
from types import SimpleNamespace
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.bindings.current_binary_catalog import current_binary_catalog, copy_current_binary


class BinaryCatalogTests(unittest.TestCase):
    def test_current_epoch_scope_handle_kind_and_capture_ownership(self):
        scope=BindingScope(1,4,'tp','gen',1,'ctx','build')
        calls=[]
        ops=SimpleNamespace(copy_current_binary_for_handle=lambda h,k: (calls.append((h,k)) or (1,b'cubin')))
        graph=SimpleNamespace(raw_cuda_graph=lambda: 123)
        def get(h=1,k=False,s=scope):
            return copy_current_binary(ops,h,k,scope=s,capture=graph)
        with current_binary_catalog(scope) as state:
            self.assertEqual(get(),get())
            self.assertEqual(len(calls),1)
            self.assertIs(state['owners'][id(graph)],graph)
            get(2);get(1,True)
            self.assertEqual(len(calls),3)
            with self.assertRaises(ValueError):get(s=replace(scope,generation='other'))
        get()
        self.assertEqual(len(calls),4)
        with current_binary_catalog(scope):get()
        self.assertEqual(len(calls),5)

    def test_failed_copy_does_not_seed_cache(self):
        scope=BindingScope(1,4,'tp','gen',1,'ctx','build')
        graph=SimpleNamespace(raw_cuda_graph=lambda: 123)
        ops=SimpleNamespace(copy_current_binary_for_handle=lambda h,k: (1,b''))
        with current_binary_catalog(scope) as state:
            with self.assertRaises(ValueError):copy_current_binary(ops,1,False,scope=scope,capture=graph)
            self.assertEqual(state['images'],{})


if __name__=='__main__':unittest.main()
