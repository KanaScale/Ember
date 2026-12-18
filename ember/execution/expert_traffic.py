"""Idle-only evaluation of destination packing. No dispatch work on graph replay."""


def destinations(ids,experts,width,source=None):
    """Coalesce top-k hits on the same owner. None means input is replicated."""
    import torch
    owners=ids//(experts//width)
    hit=torch.zeros((len(ids),width),device=ids.device,dtype=torch.bool)
    hit.scatter_(1,owners,True)
    remote=hit.clone() if source is not None else torch.zeros_like(hit)
    if source is not None:
        remote.scatter_(1,source[:,None],False)
    return hit,remote


def pack(value,index):
    return value.index_select(0,index)


def restore(rows,index,shape):
    return rows.new_zeros(shape).index_copy_(0,index,rows)


def evaluate(probes,ids,rank,width,experts):
    import torch
    hit,_=destinations(ids,experts,width)
    rows=hit.sum(0).tolist()
    # Preserve BF16 rounding of the original partial sums. Measure the best
    # case with destination indices already available on device.
    at=0
    chunks=[]
    for p in probes:
        value=p['partial']
        mask=hit[at:at+len(value),rank]
        index=mask.nonzero().flatten().to(value.device)
        chunks.append((value,index))
        at+=len(value)
    assert at==len(ids)
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    outputs=[restore(pack(v,idx),idx,v.shape) for v,idx in chunks]
    end.record()
    end.synchronize()
    assert torch.equal(torch.cat(outputs),torch.cat([v for v,_ in chunks]))
    per_row=chunks[0][0][0].nbytes
    # All ranks need each reduced output, even for a single contributing rank.
    return dict(input='replicated',rows=len(ids),destinations=rows,dispatch_bytes=0,
                routes=ids.numel(),rank=rank,both_or_more=int((hit.sum(1)>1).sum()),
                dense_bytes=at*per_row,packed_bytes=rows[rank]*(per_row+8),
                maximum=max(len(idx) for _,idx in chunks),capacity=max(len(v) for v,_ in chunks),
                pack_restore_ms=start.elapsed_time(end),exact=True)
