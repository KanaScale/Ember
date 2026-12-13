"""Associate real ATen matrix calls with CUDA nodes during a qualified SAVE.

The CUDA library owns opaque kernel parameters. This trace records matrix
resources and exact node membership, never infers pointers from saved bytes.
"""
from contextlib import contextmanager
from collections import Counter
import json
import os
from pathlib import Path

from ember.bindings.gemm_calls import CopyCall, GemmCall, MatrixView, OperatorCall, SGLANG_OPERATORS, TensorView


def cuda(api, name, *args):
    result=getattr(api,name)(*args)
    if int(result[0]):
        raise RuntimeError(f'{name}: {result[0]}')
    return result[1:]


def graph_nodes(api, graph):
    _,count=cuda(api,'cuGraphGetNodes',graph,0)
    nodes,count=cuda(api,'cuGraphGetNodes',graph,count)
    return list(nodes[:count])


@contextmanager
def trace_scope():
    if os.environ.get('EMBER_TRACE_GEMM_CALLS')!='1':
        yield
        return
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from cuda.bindings import driver
    from foundry.integration.sglang import graph_ops, runtime
    from foundry.integration.sglang.config import get_config, get_graph_extension_mode
    if get_graph_extension_mode().value!='save':
        raise ValueError('GEMM call trace requires an independent SAVE')
    original=graph_ops.capture_graph
    selection=os.environ.get('EMBER_GEMM_TRACE_INDICES','25,63')
    selected=set(range(64)) if selection=='all' else {int(x) for x in selection.split(',')}
    copy_calls=os.environ.get('EMBER_TRACE_COPY_CALLS')=='1'
    semantic_ops=os.environ.get('EMBER_TRACE_SGLANG_CALLS')=='1'

    def capture(pool, stream, forward_fn):
        index=runtime.get_state().capture_index
        if index not in selected:
            return original(pool,stream,forward_fn)
        # The runner's run_once closes over self; require the actual model owner.
        runners=[c.cell_contents for c in (forward_fn.__closure__ or ())
                 if hasattr(c.cell_contents,'model_runner')]
        if len(runners)!=1:
            raise ValueError('cannot identify matrix weight owner from runner closure')
        weights={p.untyped_storage().data_ptr():(name,p.untyped_storage().nbytes())
                 for name,p in runners[0].model_runner.model.named_parameters()}
        calls=[]
        dispatch_counts=Counter()
        arena=0x600000000000

        def view(t,cls=MatrixView):
            if not t.is_cuda:
                raise ValueError('operator resource must be a CUDA tensor')
            ptr=t.untyped_storage().data_ptr()
            if ptr in weights:
                resource='weight:'+weights[ptr][0]
                offset=t.data_ptr()-ptr
            elif arena<=ptr<arena+256*1024**3:
                resource='graph-arena'
                offset=t.data_ptr()-arena
            else:
                raise ValueError('matrix resource has no named weight or arena owner')
            return cls(resource,offset,tuple(t.shape),tuple(t.stride()),str(t.dtype).removeprefix('torch.'))

        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs=kwargs or {}
                dispatch_counts[str(func)]+=1
                is_copy=copy_calls and func in (torch.ops.aten.copy_.default,torch.ops.aten.clone.default)
                is_operator=semantic_ops and str(func) in SGLANG_OPERATORS
                if not is_copy and not is_operator and func not in (torch.ops.aten.mm.default,torch.ops.aten.mm.out):
                    return func(*args,**kwargs)
                state=cuda(driver,'cuStreamGetCaptureInfo',torch.cuda.current_stream().cuda_stream)
                if int(state[0])!=1:
                    raise ValueError('matrix trace escaped active capture')
                graph=state[2]
                before={int(n) for n in graph_nodes(driver,graph)}
                out=func(*args,**kwargs)
                new=[n for n in graph_nodes(driver,graph) if int(n) not in before]
                if not new:
                    if is_copy:
                        return out  # An alias-to-itself copy can be a no-op.
                    raise ValueError('matrix operation emitted no CUDA nodes')
                if is_operator:
                    tensors=[]
                    def argument(value):
                        if isinstance(value,torch.Tensor):
                            index=len(tensors);tensors.append(view(value,TensorView))
                            return {'tensor':index}
                        if isinstance(value,(tuple,list)):return [argument(v) for v in value]
                        return value
                    arguments=tuple(argument(v) for v in args)
                    keywords={k:argument(v) for k,v in kwargs.items()}
                    call=OperatorCall(str(func),str(func._schema),tuple(tensors),arguments,keywords)
                elif is_copy:
                    if func==torch.ops.aten.clone.default:
                        if set(kwargs)-{'memory_format'} or kwargs.get('memory_format') not in (None,torch.contiguous_format,torch.preserve_format):
                            raise ValueError('unsupported clone options')
                        call=CopyCall(view(args[0],TensorView),view(out,TensorView))
                    else:
                        if kwargs or len(args)>2 and args[2]:
                            raise ValueError('unsupported copy options')
                        call=CopyCall(view(args[1],TensorView),view(args[0],TensorView))
                else:
                    call=GemmCall(view(args[0]),view(args[1]),view(out))
                call.validate()
                calls.append(dict(**call.document(),node_handles=[int(n) for n in new],
                    actual_addresses=[t.data_ptr() for t in args if isinstance(t,torch.Tensor)],
                    torch_operator=str(func)))
                return out

        handles=[]
        def traced():
            with Trace():
                output=forward_fn()
            state=cuda(driver,'cuStreamGetCaptureInfo',torch.cuda.current_stream().cuda_stream)
            handles.extend(graph_nodes(driver,state[2]))
            return output
        graph,out=original(pool,stream,traced)
        indices={int(node):i for i,node in enumerate(handles)}
        covered=[]
        for call in calls:
            call['nodes']=[indices[h] for h in call.pop('node_handles')]
            covered+=call['nodes']
        if len(set(covered))!=len(covered):
            raise ValueError('overlapping GEMM node ownership')
        workspace=Path(get_config().workspace_dir)
        catalog=workspace/'ember-model-resources.json'
        if not catalog.exists():
            model=runners[0].model_runner.model
            entries={name:dict(address=t.untyped_storage().data_ptr(),bytes=t.untyped_storage().nbytes(),
                shape=list(t.shape),dtype=str(t.dtype)) for name,t in model.named_parameters()}
            catalog.write_text(json.dumps(entries,indent=2)+'\n')
        target=workspace/f'ember-gemm-calls-{index}.json'
        target.write_text(json.dumps(dict(version=1,capture_index=index,calls=calls,
            graph_nodes=len(handles),gemm_nodes=len(covered),full_capture_used=True,
            torch_dispatch_counts=dict(dispatch_counts)),indent=2)+'\n')
        print(f'[Ember GEMM calls] index={index} calls={len(calls)} nodes={len(covered)}',flush=True)
        return graph,out

    graph_ops.capture_graph=capture
    try:
        yield
    finally:
        graph_ops.capture_graph=original
