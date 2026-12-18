"""Idle, single-step diagnostics only. Use event intervals on the worker stream."""
import hashlib
from contextlib import contextmanager


@contextmanager
def trace_owner_rows(collective, report):
    import torch
    timings = {}
    samples = []
    def record(obj,method,label):
        fn=getattr(obj,method)
        events=timings[label]=[]
        def wrapped(x,**options):
            if label=='dispatch':
                source=x.clone()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            out=fn(x,**options)
            b.record()
            events.append((a,b))
            if label=='dispatch':
                samples.append((source,out.clone()))
            return out
        setattr(obj,method,wrapped)
    a=collective.attention
    record(a,'all_reduce','attention')
    merge = 'reduce_expert_groups' if getattr(collective,'route_slots',0) else 'all_reduce'
    record(collective,merge,'merge')
    record(collective,'all_gather','dispatch')
    try:
        yield
    finally:
        del a.all_reduce,collective.all_gather
        delattr(collective,merge)
    torch.cuda.current_stream().synchronize()
    report['ms']={k:sum(a.elapsed_time(b) for a,b in rows) for k,rows in timings.items()}
    report['calls']={k:len(rows) for k,rows in timings.items()}
    if samples:
        assert len(samples)==len(timings['merge'])
        src=torch.stack([t[0] for t in samples])
        dest=torch.stack([t[1] for t in samples])
        assert torch.equal(src,dest[:,collective.attention_owner])
        report['logical_bytes']=dest.nbytes
        report['all_rows']=hashlib.sha256(dest.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
