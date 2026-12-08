"""Isolated diagnostic hook around SGLang's full graph backend, not production."""
import json
import os
from pathlib import Path
import threading
import time
import torch


class Probe:
    def __init__(self):
        self.root = Path(os.environ['SG_DECODE_PROBE'])
        self.rank = torch.cuda.current_device()
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(256)]
        # Materialize CUDA events during the canary, before the measured wave.
        for pair in self.events:
            for event in pair:event.record()
        self.rows = []
        self.armed = False
        self.nsys = os.environ.get('SG_DECODE_NSYS') == '1'
        self.nsys_count = 0
        threading.Thread(target=self.dump_when_done, daemon=True).start()

    def dump_when_done(self):
        while not (self.root/'stop').exists():time.sleep(.05)
        torch.cuda.set_device(self.rank)
        if self.rows:self.events[len(self.rows)-1][1].synchronize()
        output = []
        for i,row in enumerate(self.rows):
            a,b = self.events[i]
            output.append(dict(row, graph_ms=a.elapsed_time(b),
                               cycle_ms=a.elapsed_time(self.events[i+1][0]) if i+1<len(self.rows) else None,
                               gap_after_ms=b.elapsed_time(self.events[i+1][0]) if i+1<len(self.rows) else None))
        (self.root/f'graph-rank-{self.rank}.json').write_text(json.dumps(output,indent=2))

    def replay(self, graph, batch):
        if not self.armed:self.armed = (self.root/'armed').exists()
        if not self.armed:return graph.replay()
        lengths = batch.seq_lens_cpu.tolist() if batch.seq_lens_cpu is not None else None
        selected = batch.batch_size == int(os.environ['SG_DECODE_BATCH']) and lengths and min(lengths) >= int(os.environ['SG_DECODE_POSITION'])
        if self.nsys and self.rank == 0 and selected:
            if self.nsys_count == 0:torch.cuda.cudart().cudaProfilerStart()
            if self.nsys_count == 16:
                self.events[len(self.rows)-1][1].synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            self.nsys_count += 1
        i = len(self.rows)
        a,b = self.events[i]
        start = time.perf_counter()
        a.record()
        graph.replay()
        b.record()
        self.rows.append(dict(batch=batch.batch_size,lengths=lengths,host_start=start,host_end=time.perf_counter()))


_probe = None


def replay(graph, batch):
    global _probe
    if _probe is None:_probe = Probe()
    return _probe.replay(graph,batch)
