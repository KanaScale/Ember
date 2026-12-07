"""Experiment-only worker instrumentation; never imported by production serving."""
import gc
import resource
import time


class Profile:
    def __init__(self, prefill, graphs, rank, collective):
        self.rank, self.collective = rank, collective
        self.active = False
        self.rows, self.gc_rows = [], []
        self.gc_start = None
        original = prefill.batch

        def batch(chunks, blocks, **kwargs):
            if not self.active:
                return original(chunks, blocks, **kwargs)
            import torch
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            start, cpu = time.monotonic(), time.thread_time()
            begin.record(collective.stream)
            result = original(chunks, blocks, **kwargs)
            end.record(collective.stream)
            after = resource.getrusage(resource.RUSAGE_THREAD)
            self.rows.append({'start':start, 'end':time.monotonic(),
                'thread_seconds':time.thread_time()-cpu,
                'involuntary_switches':after.ru_nivcsw-usage.ru_nivcsw,
                'voluntary_switches':after.ru_nvcsw-usage.ru_nvcsw,
                'tokens':sum(len(c.token_ids) for c in chunks),
                'samples':sum(c.sample for c in chunks), 'events':(begin,end)})
            return result

        prefill.batch = batch

    def on_gc(self, phase, info):
        if phase == 'start':
            self.gc_start = time.monotonic()
        elif self.gc_start is not None:
            self.gc_rows.append({'start':self.gc_start, 'end':time.monotonic(), **info})

    def control(self, action):
        if action == 'start':
            self.rows.clear()
            self.gc_rows.clear()
            gc.callbacks.append(self.on_gc)
            self.active = True
            return {'rank':self.rank, 'active':True}
        self.active = False
        gc.callbacks.remove(self.on_gc)
        self.collective.stream.synchronize()
        for row in self.rows:
            begin,end = row.pop('events')
            row['cuda_span_ms'] = begin.elapsed_time(end)
        return {'rank':self.rank,'prefill':self.rows,'gc':self.gc_rows}
