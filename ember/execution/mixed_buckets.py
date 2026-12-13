"""Adapt the audited H20 FA2 eager plan to fixed-address mixed graph storage."""
from bisect import bisect_left
from struct import pack_into


# 32 requests, d decode rows and a page per remaining prompt yield 512 - 15d.
# Keep the eager Q tile class, with bounded slack inside each class.
CAPACITIES = (48,92,128,143,152,168,192,212,256,257,302,347,392,407,452,497)
# Replace the low-value 256 bucket and the two FA3 slots. Exact 77 and 467
# avoid the measured losses of 77->92 and 467->497.
TUNED = (48,77,92,128,143,152,168,192,212,257,302,347,392,407,452,467,497)
# Frozen result of profitable_padding on the H20 C64 paired trace. A SAVE
# can take a fresh trace; LOAD only consumes the chosen routes.
PADDING = {38:48,46:48,47:48,107:128,122:128,137:143,182:192,197:212,
           272:302,346:347,481:497,482:497,488:497}
MAX_SLACK = 63
PAGE_FIELDS = ('_qo_indptr_buf','_paged_kv_indptr_buf','_paged_kv_last_page_len_buf','_paged_kv_indices_buf')


def tile_for(capacity):
    return 16 if capacity<=64 else 64 if capacity<=257 else 128


def bucket(rows, batch, plan, capacities=CAPACITIES):
    # PrefillPlanInfo in the pinned FlashInfer scheduler. Unsplit work and
    # unknown layouts keep the original eager attention and model forward.
    if (not 2<=batch<=32 or rows>capacities[-1] or len(plan)!=15 or plan[13] or not plan[14]):
        return None
    size=capacities[bisect_left(capacities,rows)]
    slack=size-rows
    if slack>MAX_SLACK or slack*3>rows or plan[3]!=tile_for(size):
        return None
    return size


def profitable_padding(trace):
    # Charge the full CPU binding cost, even if part of it can be hidden.
    samples={}
    for step in trace:
        if step.get('backend')!='fa2' or 'alternative' not in step:
            continue
        n,cap=step['rows'],step['cap']
        if not 32<=n<cap<=TUNED[-1] or cap!=TUNED[bisect_left(TUNED,n)]:
            continue
        if cap in (392,452) or cap-n>min(MAX_SLACK,n//3):
            continue
        s=samples.setdefault((n,cap),[0,0.,0])
        s[0]+=1
        s[1]+=step['alternative']-step['body']-step['bind_us']/1000
        s[2]+=step['mismatches']
    return {n:c for (n,c),(count,net,diff) in samples.items() if count>=2 and net>0 and not diff}


def compatible_rows(prefill, routes=None):
    """SAVE only. Reject padding that changes any of the four BF16 projections."""
    import torch
    layer=prefill.model.model.layers[0]
    matrices=(layer.self_attn.qkv_proj.weight,layer.self_attn.o_proj.weight,
              layer.mlp.gate_up_proj.weight,layer.mlp.down_proj.weight)
    # The same packed GEMM dimensions, dtypes, stream and BLAS workspace are
    # used by every layer. Compare every live output, excluding the padded tail.
    with torch.cuda.stream(prefill.stream),torch.inference_mode():
        gen=torch.Generator(device='cuda').manual_seed(784)
        valid=torch.zeros(2049,device='cuda',dtype=torch.int32)
        bounds=[]
        for i,cap in enumerate((*CAPACITIES,2048) if routes is None else TUNED):
            if routes is None:
                first=max(cap-MAX_SLACK,(cap*3+3)//4,CAPACITIES[i-1]+1 if i else 32)
                rows=range(first,cap)
            else:
                rows=[n for n,c in routes.items() if c==cap]
            valid[cap]=1
            for n in rows:
                valid[n]=1
            if rows:
                bounds.append((rows,cap))
        for weight in matrices:
            x=torch.randn(2048,weight.shape[1],generator=gen,device='cuda',dtype=weight.dtype)
            for sizes,cap in bounds:
                padded=torch.mm(x[:cap],weight.t())
                for rows in sizes:
                    live=torch.mm(x[:rows],weight.t())
                    valid[rows].mul_(torch.all(live==padded[:rows]))
        return valid.cpu()


def bind_rows(prefill,mode,group,stages):
    import json
    from pathlib import Path
    import time
    import torch
    import torch.distributed as dist
    tuned=prefill.config.mixed_backbone=='buckets-v2'
    if mode=='save':
        start=time.perf_counter()
        routes=None
        if tuned:
            import os
            trace=os.environ.get('EMBER_MIXED_COST_TRACE')
            routes=profitable_padding(json.loads(Path(trace).read_text())) if trace else PADDING
        allowed=compatible_rows(prefill,routes)
        dist.all_reduce(allowed,op=dist.ReduceOp.MIN,group=group)
        rows=allowed.nonzero().flatten().tolist()
        torch.cuda.empty_cache()
        stages['mixed_projection_probe_s']=time.perf_counter()-start
        stages['mixed_compatible_rows']=rows
        if tuned:
            stages['mixed_row_routes']=[[n,routes.get(n,n)] for n in rows]
    else:
        record=json.loads((Path(prefill.config.archive)/'complete.json').read_text())
        stages=record['ranks'][0]['stages']
        rows=stages['mixed_compatible_rows']
    if tuned:
        # No per-step search or cost calculation. Bind only after LOAD has
        # restored the entries. Exclude routes rejected by the GEMM probe.
        table=[None]*(TUNED[-1]+1)
        for n,c in stages['mixed_row_routes']:
            if c not in TUNED or (n!=c and c in (392,452)) or not 32<=n<=c or c-n>min(n//3,MAX_SLACK):
                raise ValueError('invalid archived mixed row route')
            table[n]=prefill.graphs.row_buckets[c]
        prefill.graphs.routes=tuple(table)
    return frozenset(rows)


def capture_layout(wrapper, capacity):
    # The native graph plan reserves scratch for the larger Q tile.
    # A fresh eager schedule is packed into it before every execution.
    p=list(wrapper._plan_info)
    tile=tile_for(capacity)
    if len(p)!=15 or not p[13] or not p[14] or p[1]!=capacity or p[3]<tile:
        raise ValueError('incompatible FA2 mixed capture layout')
    p[3]=tile
    wrapper._plan_info=p
    return tuple(p)


def pack_plan(src, live, dst, fixed, batch=32):
    """Relocate the eager scheduler's arrays, without changing its work order.

    Offsets are bytes. live[0] counts active CTAs. The graph reads the real
    query count through fixed[2] and guards surplus CTAs through fixed[12].
    """
    work,rows=live[:2]
    for index,count in ((4,work),(5,work),(6,work),  # request, query tile, KV tile
                        (7,rows+1),(8,batch+1),(9,1)):  # merge/output indptr, KV chunk
        start,end=live[index],fixed[index]
        dst[end:end+4*count]=src[start:start+4*count]
    if batch<32:
        start=fixed[8]+4*batch
        dst[start+4:start+4*(33-batch)]=bytes(dst[start:start+4])*(32-batch)
    pack_into('<I',dst,fixed[2],rows)
    mask=fixed[12]
    dst[mask:mask+fixed[0]]=bytes([1])*work+bytes(fixed[0]-work)


def bind_packet(wrapper, entries, slots):
    """Use the unused tail of FA2 integer scratch for all four page arrays."""
    import torch
    offset=max(e.layout[12]+e.layout[0] for e in entries)
    offset=(offset+255)//256*256
    raw=wrapper._int_workspace_buffer
    assert raw.dtype==torch.uint8
    fields=[]
    for name in PAGE_FIELDS:
        n=getattr(wrapper,name).numel()
        setattr(wrapper,name,raw[offset:offset+4*n].view(torch.int32))
        fields.append((offset,n))
        offset+=(4*n+15)//16*16
    if offset>raw.numel():
        raise ValueError('mixed metadata exceeds the bound FA2 workspace')
    for entry in slots:
        a=entry.attention
        a.plan_staging=torch.empty(offset,dtype=torch.uint8,pin_memory=True)
        a.plan_bytes=memoryview(a.plan_staging.numpy()).cast('B')
        a.plan_source=memoryview(a.wrapper._pin_memory_int_workspace_buffer.numpy()).cast('B')
        a.page_views=tuple(a.plan_staging[start:start+4*n].view(torch.int32).numpy() for start,n in fields)
        a.indices_offset=fields[-1][0]


def pack_pages(metadata, views, batch):
    qo,kv,last,indices=views
    qo[:batch+1]=metadata['qo'][:batch+1]
    kv[:batch+1]=metadata['kv'][:batch+1]
    last[:batch]=metadata['last'][:batch]
    pages=int(kv[batch])
    indices[:pages]=metadata['indices'][:pages]
    if batch<32:
        qo[batch+1:]=qo[batch]
        kv[batch+1:]=range(pages+1,pages+33-batch)
        last[batch:]=1
        indices[pages:pages+32-batch]=0
    return pages+32-batch


def prepare_plan(attention, entry, batch):
    w=attention.wrapper
    live=w._plan_info
    if live[0]>entry.layout[0]:
        return None
    pack_plan(attention.plan_source,live,attention.plan_bytes,entry.layout,batch)
    pages=pack_pages(attention.step_resources.metadata_arrays,attention.page_views,batch)
    attention.packet_bytes=attention.indices_offset+4*pages
    return entry


def upload_plan(attention, entry):
    # Only the serial prefill stream touches this shared destination. The
    # two host plans are prepared before drain, never over an in-flight plan.
    w=entry.attention.wrapper
    n=attention.packet_bytes
    w._int_workspace_buffer[:n].copy_(attention.plan_staging[:n],non_blocking=True)
