"""Experimental LOAD-time GEMM lowering from a representative rank's calls."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

from ember.research.gemm_binding import parse_call, require_mapped, replace_arguments
from ember.bindings.gemm_calls import OperatorCall

_owners = []  # Library workspaces and borrowed storage must outlive restored graphs.


def prepare(model):
    if os.environ.get('EMBER_BIND_GEMM_CALLS') != '1':
        raise ValueError('operator-binding overlay requires explicit opt-in')
    import torch
    from foundry.integration.sglang import runtime
    from foundry.integration.sglang.config import get_config
    from foundry import ops
    sys.path.insert(0, os.environ['EMBER_GEMM_ADAPTER'])
    import ember_gemm_resource_view as adapter
    started = time.perf_counter()
    root = Path(get_config().workspace_dir)
    rank = runtime.get_state().rank
    generation = os.getpid()
    arena = 0x600000000000
    layout = json.loads((root/'region_layout.json').read_text())
    resources = {'graph-arena': dict(address=arena,nbytes=layout['final_alloc_offset'],rank=rank,generation=generation)}
    for name, tensor in model.named_parameters():
        if tensor.dtype != torch.bfloat16:
            raise ValueError('GEMM binder requires BF16 model weights')
        resources['weight:'+name] = dict(address=tensor.untyped_storage().data_ptr(),
            nbytes=tensor.untyped_storage().nbytes(),rank=rank,generation=generation)
    reports = []
    cursor = ops.get_current_alloc_offset()
    # All temporary library allocations stay outside Foundry's deterministic arena.
    # Captures contain only matrix calls and are never executed here.
    with runtime.allocation_region_suspended():
        for path in sorted((root.parent/'gemm-calls').glob('*.json')):
            recipe = json.loads(path.read_text())
            tensors, calls = [], []
            interfaces=[]
            for row in recipe['calls']:
                call = parse_call(row)
                views = call.views
                for view in views:
                    if view.resource == 'graph-arena':
                        require_mapped(view,layout['live_ranges'])
                addresses = call.resolve(resources,rank,generation)
                tensors.append(tuple(adapter.borrow_tensor(address,list(v.shape),list(v.stride),torch.cuda.current_device(),v.dtype)
                    for address,v in zip(addresses,views)))
                calls.append(row)
                if isinstance(call,OperatorCall):
                    _,name,overload=call.operator.split('.')
                    function=getattr(getattr(torch.ops.sglang,name),overload)
                    if str(function._schema)!=call.schema:
                        raise ValueError('operator interface changed since recipe export')
                    interfaces.append((function,call))
                else:
                    interfaces.append(None)
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph,stream=stream):
                for row, operands, interface in zip(calls,tensors,interfaces):
                    if interface is not None:
                        function,call=interface
                        args,kwargs=call.invocation(operands)
                        function(*args,**kwargs)
                    elif row['call']['operator']=='aten.mm':
                        left,right,out=operands
                        torch.mm(left,right,out=out)
                    else:
                        source,destination=operands
                        destination.copy_(source)
            ordered=adapter.ordered_nodes(graph.raw_cuda_graph())
            if len(ordered)!=sum(len(row['nodes']) for row in calls):
                raise ValueError('operator library emitted a different node count')
            handles=[]
            cursor_node=0
            for row in calls:
                length=len(row['nodes'])
                handles.append(ordered[cursor_node:cursor_node+length])
                cursor_node+=length
            replacements = [(index,expected,adapter.kernel_record(int(handle)))
                for row,nodes in zip(calls,handles)
                for index,expected,handle in zip(row['nodes'],row['kernels'],nodes)]
            descriptor_path = root/recipe['descriptor']
            descriptor = json.loads(descriptor_path.read_text())
            common = (root/descriptor['common']).read_bytes()
            target = root/descriptor['binding']
            old = target.read_bytes()
            new = replace_arguments(common,old,replacements)
            target.write_bytes(new)
            descriptor['binding_crc32'] = zlib.crc32(new)
            descriptor['binding_sha256'] = hashlib.sha256(new).hexdigest()
            memset=[dict(node=index,params=generated['params']) for index,_,generated in replacements
                if generated.get('type')=='MemsetNode']
            if memset:
                descriptor['format']=2
                descriptor['memset_bindings']=memset
            descriptor_path.write_text(json.dumps(descriptor)+'\n')
            _owners.append((graph,stream,tensors,model))
            reports.append(dict(graph=recipe['descriptor'],matrix_calls=len(calls),nodes=len(replacements),
                changed_bytes=sum(a!=b for a,b in zip(old,new))))
    if ops.get_current_alloc_offset()!=cursor:
        raise ValueError('GEMM lowering changed deterministic allocation cursor')
    result = dict(rank=rank,seconds=time.perf_counter()-started,graphs=reports,
        full_model_forward_calls=0,full_model_capture_calls=0,
        non_gemm_capture_backed=True,representative_rank_recipe=0)
    (root/'gemm-binding-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('[Ember GEMM binding] '+json.dumps(result),flush=True)
