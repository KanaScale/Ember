"""Qualified compact CuTe norm ABI, bound from current Framework state.

The compact ABI comes from the generated host IR (tensor pointer + dynamic
int64 row count); kernel selection and launch dimensions use backend objects.
The compiled host's own init/load functions materialize a private library.
No warmup kernel execution or CUDA graph capture is used by this producer.
"""
import ctypes, hashlib, importlib, inspect, struct, time
from pathlib import Path

from ember.bindings.foundry_binary_identity import identify_current_binary
from experiments.current_norm_descriptors import CurrentNormDescriptors


class CurrentCuTeLibrary:
    def __init__(self,compiled,device):
        from cuda.bindings import runtime
        self.compiled=compiled;self.runtime=runtime;self.library=None
        value=ctypes.c_void_p()
        init=ctypes.CFUNCTYPE(ctypes.c_int32,ctypes.c_void_p)(compiled.engine.lookup('cuda_init'))
        load=ctypes.CFUNCTYPE(ctypes.c_int32,ctypes.c_void_p,ctypes.c_int32)(compiled.engine.lookup('cuda_load_to_device'))
        status=init(ctypes.byref(value))
        if status:raise RuntimeError(f'CuTe library init failed: {status}')
        self.library=runtime.cudaLibrary_t(value.value)
        status=load(ctypes.byref(value),device)
        if status:raise RuntimeError(f'CuTe library load failed: {status}')

    def kernel(self,symbol):
        status,kernel=self.runtime.cudaLibraryGetKernel(self.library,symbol.encode())
        if status:raise RuntimeError(f'CuTe kernel lookup failed: {status}')
        return int(kernel)

    def __del__(self):
        if getattr(self,'library',None) is not None:
            self.runtime.cudaLibraryUnload(self.library);self.library=None


def prepare_backend(model, scope, adapter, ops, dtype, width):
    import torch
    import flashinfer.norm as norm
    if norm._USE_CUDA_NORM:
        raise ValueError('CuTe descriptor requires the original CuTe norm backend')
    key=(scope,dtype,width)
    states=getattr(model,'_ember_cute_norm_states',None)
    if states is None:states={};model._ember_cute_norm_states=states
    if key in states:return states[key]
    states[key]=state={}
    for fused in (False,True):
        suffix='fused_add_rmsnorm' if fused else 'rmsnorm'
        backend=importlib.import_module('flashinfer.norm.kernels.'+suffix)
        cls=backend.FusedAddRMSNormKernel if fused else backend.RMSNormKernel
        dtype_name=backend._torch_dtype_to_str(dtype)
        sm=backend.get_sm_version(torch.device('cuda',scope.device))
        config=cls(backend.get_cutlass_dtype(dtype_name),width,0.,sm_version=sm)
        if config.cluster_n!=1:raise ValueError('clustered norm requires a separate launch contract')
        compiled=getattr(backend,'_get_compiled_'+suffix+'_kernel')(dtype_name,width,0.,True,sm,contiguous=True)
        # Pin the generated ABI structure, not just byte slot lengths.
        signature=next(line for line in str(compiled.ir_module).splitlines()
            if line.startswith('  llvm.func @'+compiled.function_name+'('))
        tensor='!llvm.struct<(ptr<1>, struct<(i64, struct<()>)>)>'
        weight='!llvm.struct<(ptr<1>, struct<(struct<()>, struct<()>)>)>'
        types=(tensor,tensor,weight) if fused else (tensor,weight,tensor)
        for i,t in enumerate((*types,'i64','f32','!llvm.ptr')):
            if f'%arg{i}: {t}' not in signature:raise ValueError('unqualified CuTe generated norm ABI')
        symbols=tuple(compiled.kernel_info)
        if len(symbols)!=1:raise ValueError('norm must dispatch one kernel')
        library=CurrentCuTeLibrary(compiled,scope.device)
        metadata=dict(adapter.current_function_record(library.kernel(symbols[0]),True))
        sizes=(16,16,8,8,4) if fused else (16,8,16,8,4)
        if tuple(size for _,size in metadata['parameter_spans'])!=sizes:raise ValueError('current CuTe ABI differs from generated host IR')
        crc,binary=ops.copy_current_binary_for_handle(metadata['binary_handle'],metadata['library_kernel'])
        identity=identify_current_binary(binary,expected_foundry_crc64=crc)
        metadata.update(binary_hash=crc,binary_sha256=identity.sha256,binary_bytes=binary)
        state[fused]=(library,config,metadata,hashlib.sha256(Path(inspect.getfile(backend)).read_bytes()).hexdigest())
    return state


def lower_cute_norm_descriptors(model,source,arena,adapter,ops,structure,batch_size):
    import torch
    started=time.monotonic();scope=arena.scope
    nodes={n.id:n for n in structure.nodes};records=[];weights=[];scalars=[];held=[]
    for row in source['calls']:
        fused=row['family']=='fused_rmsnorm'
        if row['family'] not in ('rmsnorm','fused_rmsnorm'):raise ValueError('unsupported norm')
        weight=model.get_parameter(row['weight_name']);width=weight.numel()
        if weight.dtype not in (torch.bfloat16,torch.float16) or weight.ndim!=1 or weight.stride()!=(1,):raise ValueError('unsupported norm weight')
        norm_name=row['weight_name'].rsplit('.',1)[0];norm=model.get_submodule(norm_name)
        epsilon=float(norm.variance_epsilon)
        if epsilon!=row['epsilon']:raise ValueError('norm scalar specialization changed')
        state=prepare_backend(model,scope,adapter,ops,weight.dtype,width)
        compiled,config,metadata,_=state[fused]
        geometry=(config.num_threads,1,1,(batch_size+config.rows_per_block-1)//config.rows_per_block,1,1,config._smem_size_in_bytes())
        node=nodes[row['node_id']]
        if geometry!=node.launch or tuple(metadata['function_attributes'])!=node.function_attributes:raise ValueError('current CuTe specialization differs from template')
        extent=batch_size*width*weight.element_size()
        x=struct.pack('<Qq',arena.resolve(row['input_offset'],extent),batch_size)
        other='residual_offset' if fused else 'output_offset'
        y=struct.pack('<Qq',arena.resolve(row[other],extent),batch_size)
        w=struct.pack('<Q',weight.data_ptr())
        arguments=(x,y,w) if fused else (x,w,y)
        arguments+= (struct.pack('<q',batch_size),struct.pack('<f',epsilon))
        records.append(dict(metadata,node_id=row['node_id'],family=row['family'],geometry=geometry,
            arguments=tuple(dict(offset=offset,size=size,bytes=raw) for (offset,size),raw in zip(metadata['parameter_spans'],arguments,strict=True)),extra=b'',native_node_handle=0))
        weights.append((row['weight_name'],weight,weight.data_ptr(),weight.untyped_storage()._cdata))
        scalars.append((norm_name,norm,epsilon));held.append(compiled)
    owner=CurrentNormDescriptors(scope,arena,model,tuple(held),tuple(weights),tuple(scalars),tuple(records),time.monotonic()-started,
        producer='current-cute-compiled-abi',current_launch=False)
    owner.require_live();return owner
