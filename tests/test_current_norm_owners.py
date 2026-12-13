"""Lifetime checks for current compiler libraries and Framework norm resources."""
import ctypes
import gc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ember.bindings.binding_identity import BindingScope
from experiments.current_cute_norm_descriptors import CurrentCuTeLibrary
from experiments.current_norm_descriptors import CurrentNormDescriptors


class CurrentNormOwnerTests(unittest.TestCase):
    def library_fixture(self, load_status=0):
        calls=[]
        @ctypes.CFUNCTYPE(ctypes.c_int32,ctypes.c_void_p)
        def init(pointer):
            ctypes.cast(pointer,ctypes.POINTER(ctypes.c_void_p))[0]=4096
            calls.append('init');return 0
        @ctypes.CFUNCTYPE(ctypes.c_int32,ctypes.c_void_p,ctypes.c_int32)
        def load(pointer,device):
            calls.append(('load',device));return load_status
        callbacks={'cuda_init':init,'cuda_load_to_device':load}
        compiled=SimpleNamespace(engine=SimpleNamespace(lookup=lambda name:ctypes.cast(callbacks[name],ctypes.c_void_p).value))
        runtime=SimpleNamespace(cudaLibrary_t=int,
            cudaLibraryGetKernel=lambda lib,name:(0,8192),
            cudaLibraryUnload=lambda lib:calls.append(('unload',lib)))
        modules={'cuda':SimpleNamespace(),'cuda.bindings':SimpleNamespace(runtime=runtime)}
        return compiled,calls,modules,callbacks

    def test_library_is_retained_by_graph_owner_and_unloaded_once(self):
        compiled,calls,modules,callbacks=self.library_fixture()
        with patch.dict('sys.modules',modules):library=CurrentCuTeLibrary(compiled,2)
        self.assertEqual(library.kernel('current_kernel'),8192)
        owner=SimpleNamespace(backend=(library,))
        del library;gc.collect()
        self.assertEqual(calls,['init',('load',2)])
        self.assertIs(owner.backend[0].compiled,compiled)
        del owner;gc.collect()
        self.assertEqual(calls[-1],('unload',4096))
        self.assertEqual(calls.count(('unload',4096)),1)

    def test_failed_device_load_releases_only_its_new_library(self):
        compiled,calls,modules,callbacks=self.library_fixture(load_status=7)
        with patch.dict('sys.modules',modules):
            with self.assertRaisesRegex(RuntimeError,'load failed: 7'):
                CurrentCuTeLibrary(compiled,0)
        gc.collect()
        self.assertEqual(calls,['init',('load',0),('unload',4096)])

    def test_framework_weight_scalar_and_arena_owners(self):
        scope=BindingScope(0,1,'group','generation',0,'context','model')
        storage=SimpleNamespace(_cdata=100)
        tensor=SimpleNamespace(data_ptr=lambda:4096,untyped_storage=lambda:storage)
        norm=SimpleNamespace(variance_epsilon=1e-6)
        parameters={'norm.weight':tensor};modules={'norm':norm};live=[True]
        def check_arena(given):
            scope.require_same(given)
            if not live[0]:raise ValueError('arena expired')
        arena=SimpleNamespace(lease=SimpleNamespace(require_live=check_arena))
        model=SimpleNamespace(get_parameter=parameters.__getitem__,get_submodule=modules.__getitem__)
        owner=CurrentNormDescriptors(scope,arena,model,object(),
            (('norm.weight',tensor,4096,100),),(('norm',norm,1e-6),),(),0.)
        owner.require_live()
        parameters['norm.weight']=SimpleNamespace()
        with self.assertRaisesRegex(ValueError,'weight owner changed'):owner.require_live()
        parameters['norm.weight']=tensor;norm.variance_epsilon=1e-5
        with self.assertRaisesRegex(ValueError,'scalar owner changed'):owner.require_live()
        norm.variance_epsilon=1e-6;live[0]=False
        with self.assertRaisesRegex(ValueError,'arena expired'):owner.require_live()


if __name__=='__main__':unittest.main()
