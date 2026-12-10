"""Experiment-only mixed-forward timing, no per-step GPU synchronization."""
import json,os,time
from pathlib import Path


def install(prefill, preparation, graphs, rank):
    import torch
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(64)]
    for pair in events:
        for event in pair:event.record(prefill.stream)
    prefill.stream.synchronize()
    rows=[]
    batch=prefill.batch
    def traced(chunks,tables,**kwargs):
        index=len(rows);a,b=events[index]
        prepared=kwargs.get('prepared');attention=prepared[0] if prepared else prefill.attention
        mixed=kwargs.get('mixed_decode')
        row=dict(index=index,rows=[len(c.token_ids) for c in chunks],sample_rows=sum(c.sample for c in chunks),
                 mixed_decode_rows=len(mixed.tasks) if mixed else 0,backend=attention.wrapper._backend,
                 start_ns=time.perf_counter_ns(),graph=hasattr(attention,'graph_entry'))
        a.record(prefill.stream)
        result=batch(chunks,tables,**kwargs)
        b.record(prefill.stream)
        row['host_ms']=(time.perf_counter_ns()-row['start_ns'])/1e6
        rows.append(row)
        return result
    prefill.batch=traced
    close=graphs.close_prefill
    def finish():
        prefill.stream.synchronize()
        for row,pair in zip(rows,events):row['stream_ms']=pair[0].elapsed_time(pair[1])
        directory=Path(os.environ['MIXED_FORWARD_PROBE']);directory.mkdir(parents=True,exist_ok=True)
        (directory/f'rank{rank}.json').write_text(json.dumps(rows,indent=2))
        return close()
    graphs.close_prefill=finish
