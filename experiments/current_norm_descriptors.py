"""Framework addresses + backend launch descriptions -> current native records."""
from dataclasses import dataclass
from functools import lru_cache
import os,time

from ember.bindings.launch_descriptor import LaunchDescriptor
from ember.bindings.owner_validation import shared_owner_check
from ember.bindings.foundry_binary_identity import identify_current_binary


@lru_cache(maxsize=2)
def install_backend(path):
    import tvm_ffi
    import flashinfer.norm as norm
    module=tvm_ffi.load_module(path)
    # Both experimental arms use the same normal execution implementation.
    norm.get_norm_module=lambda: module
    return module


@dataclass
class CurrentNormDescriptors:
    scope: object
    arena: object
    model: object
    backend: object
    weight_snapshots: tuple
    norm_snapshots: tuple
    records: tuple
    seconds: float
    producer: str = 'backend-explicit-launch-descriptor'
    local_capture_calls: int = 0
    current_launch: bool = True

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:self.scope.require_same(scope)
        self.arena.lease.require_live(self.scope)
        for name,tensor,address,storage in self.weight_snapshots:
            current=self.model.get_parameter(name)
            if current is not tensor or current.data_ptr()!=address or current.untyped_storage()._cdata!=storage:
                raise ValueError('current norm weight owner changed')
        for name,module,epsilon in self.norm_snapshots:
            if self.model.get_submodule(name) is not module or module.variance_epsilon!=epsilon:
                raise ValueError('current norm scalar owner changed')


def lower_norm_descriptors(model, source, arena, adapter, ops, structure, batch_size):
    import torch
    from sgl_kernel.utils import is_arch_support_pdl
    if os.environ.get('EMBER_CURRENT_BATCH_BINDING')!='1':
        raise ValueError('explicit norm requires the current batch consumer')
    started=time.monotonic()
    module=install_backend(os.environ['EMBER_NORM_DESCRIPTOR_MODULE'])
    scope=arena.scope
    state=getattr(model,'_ember_norm_descriptor_state',None)
    if state is None or state['scope']!=scope or state['backend'] is not module:
        state=dict(scope=scope,backend=module,descriptors={},functions={},images={})
        model._ember_norm_descriptor_state=state
    by_node={n.id:n for n in structure.nodes};records=[];snapshots=[];norm_snapshots=[]
    for row in source['calls']:
        family=row['family'];fused=family=='fused_rmsnorm'
        if family not in ('rmsnorm','fused_rmsnorm'):raise ValueError('unsupported norm family')
        weight=model.get_parameter(row['weight_name'])
        norm_name=row['weight_name'].rsplit('.',1)[0]
        norm_module=model.get_submodule(norm_name)
        epsilon=float(norm_module.variance_epsilon)
        if epsilon!=row['epsilon']:raise ValueError('current norm specialization changed')
        if weight.dtype not in (torch.float16,torch.bfloat16) or weight.ndim!=1 or weight.stride()!=(1,) or weight.device.index!=scope.device:
            raise ValueError('invalid current norm weight')
        width=weight.numel();dtype=int(weight.dtype==torch.bfloat16);pdl=bool(is_arch_support_pdl())
        key=(fused,dtype,batch_size,width,epsilon,pdl)
        if key not in state['descriptors']:
            desc=LaunchDescriptor.from_backend(module.ember_norm_descriptor(
                fused,dtype,scope.device,batch_size,width,width,width,epsilon,pdl))
            fkey=(desc.function,width)
            if fkey not in state['functions']:
                metadata=dict(adapter.current_function_record(desc.function,desc.library_kernel))
                desc.check_abi(metadata['parameter_spans'])
                image_key=(metadata['binary_handle'],metadata['library_kernel'])
                if image_key not in state['images']:
                    crc,binary=ops.copy_current_binary_for_handle(*image_key)
                    identity=identify_current_binary(binary,expected_foundry_crc64=crc)
                    state['images'][image_key]=(identity,binary)
                identity,binary=state['images'][image_key]
                metadata.update(binary_hash=identity.foundry_crc64,binary_sha256=identity.sha256,binary_bytes=binary)
                state['functions'][fkey]=metadata
            state['descriptors'][key]=(desc,state['functions'][fkey])
        desc,metadata=state['descriptors'][key]
        original=by_node[row['node_id']]
        # Stream-launch PDL is represented by captured dependency edges, not
        # necessarily by the graph node extension attribute. The native batch
        # consumer preserves the template's edges and node attributes unchanged.
        if desc.pdl!=pdl:raise ValueError('backend ignored current PDL selection')
        if original.kind!=0:raise ValueError('norm requires a kernel node')
        extent=batch_size*width*weight.element_size()
        other='residual_offset' if fused else 'output_offset'
        addresses={0:arena.resolve(row['input_offset'],extent),
                   1:arena.resolve(row[other],extent),2:weight.data_ptr()}
        bound=desc.bind(addresses)
        record=dict(metadata,node_id=row['node_id'],family=family,geometry=desc.geometry,
            arguments=tuple(dict(offset=offset,size=size,bytes=raw) for (offset,size),raw in zip(metadata['parameter_spans'],bound,strict=True)),
            extra=b'',native_node_handle=0,producer='backend-explicit-launch-descriptor')
        records.append(record)
        snapshots.append((row['weight_name'],weight,weight.data_ptr(),weight.untyped_storage()._cdata))
        norm_snapshots.append((norm_name,norm_module,epsilon))
    result=CurrentNormDescriptors(scope,arena,model,module,tuple(snapshots),tuple(norm_snapshots),tuple(records),time.monotonic()-started)
    result.require_live();return result
