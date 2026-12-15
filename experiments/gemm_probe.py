"""Pre-SAVE selection from transient rank-local projection graphs, without a model archive."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys
import time

from ember.execution.decode_buckets import DecodeBuckets
from experiments.gemm_buckets import candidates, choose, transitions
from experiments.plan_decode_buckets import load_profile


def projections(local):
    """(K, N) for the packed dense decoder's four repeated BF16 projections."""
    h = local.hidden_size
    q = local.num_attention_heads * local.head_dim
    kv = local.num_key_value_heads * local.head_dim
    return ((h,q+2*kv),(q,h),(h,2*local.intermediate_size),(local.intermediate_size,h))


def kernel_names(graph):
    from cuda.bindings import driver as cu

    def call(fn,*args):
        status,*values = fn(*args)
        if int(status):
            raise RuntimeError(f'{fn.__name__}: {status}')
        return values

    handle = cu.CUgraph(graph.raw_cuda_graph())
    _,count = call(cu.cuGraphGetNodes,handle,0)
    nodes,_ = call(cu.cuGraphGetNodes,handle,count)
    names = []
    for node in nodes[:count]:
        if call(cu.cuGraphNodeGetType,node)[0] == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            params, = call(cu.cuGraphKernelNodeGetParams,node)
            name, = call(cu.cuFuncGetName,params.func)
            names.append(name.decode())
    return names


def measure(shapes,sizes,stream):
    import torch
    from ember.resources.blas_workspace import BLAS_BYTES, BlasWorkspace
    scratch = BlasWorkspace(torch.empty(BLAS_BYTES,device='cuda',dtype=torch.uint8),stream)
    try:
        # Independent aligned tensors, contiguous weights transposed like the packed layer.
        def matrix(m,n):
            return torch.ones((m,n),device='cuda',dtype=torch.bfloat16)
        operands = [(matrix(sizes[-1],k),matrix(n,k).t(),matrix(sizes[-1],n)) for k,n in shapes]
        def layer(b):
            for x,w,y in operands:
                torch.mm(x[:b],w,out=y[:b])

        result = {}
        for b in sizes:
            layer(b)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            g.capture_begin()
            layer(b)
            g.capture_end()
            names = kernel_names(g)
            if sum(name.startswith('nvjet_') for name in names)!=len(shapes):
                raise ValueError(f'unrecognized dense projection kernels at B{b}: {names}')
            g.instantiate()
            for _,_,out in operands:
                out[:b].zero_()
            for _ in range(2):
                g.replay()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
            events[0].record()
            for event in events[1:]:
                g.replay()
                event.record()
            events[-1].synchronize()
            ms = [a.elapsed_time(z) for a,z in zip(events,events[1:])]
            for (k,_),(_,_,out) in zip(shapes,operands):
                if not torch.all(out[:b]==k).item():
                    raise ValueError('projection replay validation failed')
            result[b] = dict(kernels=names,ms=ms)
            g.reset()
        return result
    finally:
        stream.synchronize()
        scratch.close()


def select(profile,hist,ranks,*,cost_mib=4,min_share=.01,tolerance=.005):
    sizes = DecodeBuckets.resolve(profile['max_batch'],'step4').sizes
    if len(ranks)!=profile['world_size'] or any(set(r)!=set(sizes) for r in ranks):
        raise ValueError('incomplete projection sweep')
    changes = {}
    costs = {}
    for rank in ranks:
        signatures = {}
        for b,s in rank.items():
            signatures[b] = Counter(k for k in s['kernels'] if k.startswith('nvjet_'))
            if (sum(signatures[b].values())!=4 or len(s['ms'])!=8 or
                    not all(math.isfinite(t) and t>0 for t in s['ms'])):
                raise ValueError('invalid projection sample')
            costs[b] = max(costs.get(b,0),median(s['ms']))
        for b,fraction in transitions(signatures).items():
            changes[b] = max(changes.get(b,0),fraction)
    boundaries,hot = candidates(profile,hist,changes,min_share)
    # The fixed projection graphs execute bucket rows regardless of padding.
    times = {(n,b):costs[b] for n in hot for b in sizes if n<=b}
    result = choose(profile['max_batch'],hot,boundaries,times,available_bytes=profile['available_bytes'],
                    cost_bytes=cost_mib*2**20,tolerance=tolerance)
    return dict(result,profile=profile,hot=hot,boundaries=boundaries,changes=changes,
                layer_gemm_ms=costs,min_share=min_share,cost_mib=cost_mib)


def main(config_path,output):
    import torch
    from ember.models.dense_tp import local_config
    from ember.models.qwen3 import Qwen3Config
    cfg = json.loads(config_path.read_bytes())
    model = json.loads((Path(cfg['model'])/'config.json').read_bytes())
    local = local_config(Qwen3Config.from_dict(model),cfg['world_size'])
    if (local.attention_bias or cfg['dtype']!='bfloat16' or not cfg['shared_blas_workspace']
            or not cfg['decode_fastpath']):
        raise ValueError('expected matching unquantized dense BF16 TP configuration')
    sizes = DecodeBuckets.resolve(cfg['max_batch'],'step4').sizes
    shapes = projections(local)
    ranks = []
    started = time.perf_counter()
    if 'workload' in cfg:
        from cuda.bindings import driver as cu
        from ember.cache.kv_vmm import checked
        from ember.distributed.config import ParallelConfig
        from experiments.decode_forecast import forecast
        workload,budget = cfg.pop('workload'),cfg.pop('budget_mib')
        config = ParallelConfig(**cfg)
        torch.cuda.init()
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = 0
        granularity = checked(cu.cuMemGetAllocationGranularity(prop,
            cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        profile,hist = forecast(config,local,shapes,workload,budget,granularity)
        profile['forecast_seconds'] = time.perf_counter()-started
        workers = None
    else:
        profile,hist,workers = load_profile(Path(cfg['history']),cfg['budget_mib'])
        if (profile['world_size']!=cfg['world_size'] or cfg['max_batch']!=profile['max_batch']
                or len(workers)!=cfg['world_size']):
            raise ValueError('LOAD profile does not match deployment')
    for i in range(cfg['world_size']):
        with torch.cuda.device(i),torch.inference_mode():
            c = workers[i]['compatibility'] if workers else None
            if c and (model!=c['model'] or c['device']!=torch.cuda.get_device_name()
                    or c['torch']!=str(torch.__version__) or c['cuda']!=torch.version.cuda
                    or c['configuration']['dtype']!=cfg['dtype']):
                raise ValueError('LOAD profile differs from probe hardware, model or backend')
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                ranks.append(measure(shapes,sizes,stream))
            torch.cuda.empty_cache()
    result = select(profile,hist,ranks)
    result['probe_seconds'] = time.perf_counter()-started
    (output/'samples.json').write_text(json.dumps(dict(shapes=shapes,ranks=ranks),indent=2))
    (output/'selection.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
