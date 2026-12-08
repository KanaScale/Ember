"""Experiment-only host/CUDA tracing; installed into a frozen diagnostic copy."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time

active = False
records = []
local = threading.local()
sequence = 0
gpu_steps = []
event_pool = []
current_gpu = None
anchor = None
nsys_count = 0


def log(name, start, end=None, **data):
    if active:
        records.append(dict(name=name, start=start, end=time.perf_counter() if end is None else end,
                            seq=getattr(local, 'seq', -1), thread=threading.get_ident(), **data))


def bind_sink(sink, prompt):
    local.sink = id(sink)
    log('http_request', time.perf_counter(), sink=id(sink), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


def sink_get(sink, tokens):
    log('sink_get', time.perf_counter(), sink=id(sink), count=len(tokens))


def http_begin():
    return time.perf_counter()


def http_end(start, tokens):
    log('http_write', start, sink=getattr(local, 'sink', -1), count=len(tokens))


def wrap(obj, method, name=None):
    original = getattr(obj, method)
    def traced(*args, **kwargs):
        if not active:
            return original(*args, **kwargs)
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            log(name or method, start)
    setattr(obj, method, traced)


def install_engine(engine):
    original = engine._rpc
    def rpc(op, **kwargs):
        global sequence
        if not active:
            return original(op, **kwargs)
        sequence += 1
        local.seq = sequence
        start = time.perf_counter()
        kwargs['_timeline_seq'] = sequence
        try:
            return original(op, **kwargs)
        finally:
            log('rpc', start, op=op)
    engine._rpc = rpc
    for method in ('_send_all', '_receive_all'):
        wrap(engine, method)
    for method in ('plan_iteration', 'submit_decode', 'resolve_decode', 'submit_prefill', 'complete_chunk'):
        wrap(engine.scheduler, method, 'scheduler.' + method)
    publish = engine._publish
    def publication(sampled, completed):
        start = time.perf_counter()
        if active:
            for key, request in sampled.items():
                sink = engine._sinks.get(key)
                log('publish_token', start, request=key, sink=id(sink), count=len(request.generated))
        result = publish(sampled, completed)
        log('publish', start, count=len(sampled))
        return result
    engine._publish = publication


class ConnectionTrace:
    def __init__(self, connection):
        self.connection = connection

    def recv(self):
        start = time.perf_counter()
        command = self.connection.recv()
        local.seq = command.get('_timeline_seq', -1)
        log('worker_recv', start, op=command.get('op'))
        return command

    def send(self, value):
        start = time.perf_counter()
        self.connection.send(value)
        log('worker_send', start, completed=len(value.get('completed', {})))


class GraphTrace:
    def __init__(self, graph):
        self.graph = graph

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def replay(self):
        if not active or current_gpu is None:
            return self.graph.replay()
        import torch
        events = current_gpu['events']
        events[1].record(torch.cuda.current_stream())
        start = time.perf_counter()
        self.graph.replay()
        log('graph_launch_host', start)
        events[2].record(torch.cuda.current_stream())


def install_worker(graphs, preparation, pipeline, relay, connection):
    for entry in graphs.entries.values():
        entry.graph = GraphTrace(entry.graph)
    execute = graphs.execute
    def execution(plan, *args, **kwargs):
        global current_gpu, nsys_count
        if not active:
            return execute(plan, *args, **kwargs)
        import torch
        if (os.environ.get('DECODE_TIMELINE_NSYS') and torch.cuda.current_device()==0
                and len(plan.tasks)==int(os.environ['DECODE_NSYS_BATCH'])
                and min(t.position for t in plan.tasks)>=int(os.environ['DECODE_NSYS_POSITION'])):
            if nsys_count==0:
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push('DECODE_KERNELS')
            if nsys_count==16:
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
            nsys_count+=1
        step = dict(seq=getattr(local, 'seq', -1), ticket=kwargs.get('ticket'),
                    batch=len(plan.tasks), requests=[t.request_id for t in plan.tasks],
                    positions=[t.position for t in plan.tasks], events=event_pool[len(gpu_steps)])
        gpu_steps.append(step)
        current_gpu = step
        step['host_start'] = time.perf_counter()
        step['events'][0].record(torch.cuda.current_stream())
        try:
            return execute(plan, *args, **kwargs)
        finally:
            step['events'][3].record(torch.cuda.current_stream())
            step['host_end'] = time.perf_counter()
            current_gpu = None
            log('decode_submit_host', step['host_start'], batch=step['batch'])
    graphs.execute = execution
    wrap(graphs, '_fill', 'input_fill_host')
    wrap(preparation, 'prepare', 'worker_prepare')
    wrap(pipeline, 'drain', 'worker_drain')
    wrap(pipeline, 'submit', 'worker_fence_submit')
    wrap(relay, 'collect', 'token_collect')
    wrap(relay, 'capture_rows', 'token_copy_submit')
    wrap(relay, 'resolve_inputs', 'device_token_input')
    return ConnectionTrace(connection)


def start_worker(stream):
    global active, anchor, event_pool, gpu_steps, records
    import torch
    event_pool = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(4)) for _ in range(512)]
    for events in event_pool:
        for event in events:
            event.record(stream)
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record(stream)
    anchor.synchronize()  # Before the measured wave only.
    gpu_steps, records = [], []
    active = True


def stop_worker(path):
    global active
    # The normal command boundary drained the existing worker completion event.
    active = False
    steps = []
    for step in gpu_steps:
        events = step['events']
        steps.append({**{k:v for k,v in step.items() if k != 'events'},
                      'gpu_ms': [anchor.elapsed_time(event) for event in events],
                      'fill_ms': events[0].elapsed_time(events[1]),
                      'graph_ms': events[1].elapsed_time(events[2]),
                      'output_ms': events[2].elapsed_time(events[3]),
                      'total_ms': events[0].elapsed_time(events[3])})
    Path(path).write_text(json.dumps({'records':records, 'gpu_steps':steps}))
    return {'gpu_steps':len(steps)}


def start_engine():
    global active, records, sequence
    records, sequence = [], 0
    active = True


def stop_engine(path):
    global active
    active = False
    Path(path).write_text(json.dumps({'records':records}))
