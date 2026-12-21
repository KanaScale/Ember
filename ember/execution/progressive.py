"""Run ordered startup chunks while weights and the execution image are loading."""
import time


def preview(requests, config, ranks):
    """Dry-run the ordinary scheduler until the first sampling iteration."""
    from dataclasses import replace
    from ember.scheduling.scheduler import Scheduler
    from ember.cache.kv_residency import KVResidencyTracker
    from ember.cache.capacity_plan import agreed_kv_capacity, physical_kv_budget, capped_kv_budget

    packet = dict(op='initial_prefill', batches=[], groups=1)
    plans = [r['kv_residency'] for r in ranks]
    if (config.memory_isolation == 'kv' or config.reclaim_windows or not plans[0]
            or plans[0]['version'] != 4 or any(p != plans[0] for p in plans)):
        return packet
    n = agreed_kv_capacity(ranks)
    width = plans[0]['blocks_per_group']
    tracker = KVResidencyTracker(width)
    s = Scheduler(max_batch=config.max_batch, max_context=config.max_context,
                  block_size=config.block_size, num_blocks=n, paged_context=True)
    policy = config.schedule
    if policy.graph_policy:
        s.configure_graph_schedule(policy.graph_policy, ())
    if config.device_memory_budget_mib:
        snapshots = [r['budget_snapshot'] for r in ranks]
        if not all(snapshots):
            return packet
        budget = physical_kv_budget(plans, snapshots,
            (config.load_device_memory_budget_mib or config.device_memory_budget_mib)*1024**2,
            fixed_groups=config.load_kv_groups)
        limit = capped_kv_budget(budget, config.kv_budget_mib or None)['kv_group_limit']
        s.configure_budget(tracker,limit,lifetime=config.lifetime_admission)
    else:
        s.blocks.configure_residency(tracker)
    for request in requests[:config.max_batch]:
        s.submit(replace(request, generated=[]))
    options = policy.iteration_options(config.max_batch)
    # Bound startup work even when ordinary chunking uses tiny buckets.
    for _ in range(2):
        plan = s.plan_iteration(**options)
        chunks = plan.prefills
        if not chunks or s.preemptions or plan.decode.tasks:
            break
        tables = tuple(s.get(c.request_id).blocks for c in chunks)
        packet['groups'] = max(packet['groups'], 1 + max(map(max, tables)) // width)
        packet['batches'].append((tuple(chunks), tables, plan.copies))
        if any(c.sample for c in chunks):
            break
        s.complete_copies(plan.copies)
        for chunk in chunks:
            s.complete_chunk(chunk, None)
    return packet


def _prepare(p, batch, *, retain_metadata=False):
    import torch
    chunks, tables, copies = batch
    c = p.model.config
    with torch.cuda.stream(p.stream), torch.inference_mode():
        p.cache.copy_pages(copies)
        p.attention.plan_batch(chunks, tables, page_size=p.config.block_size,
            num_qo_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim, dtype=p.cache.key.dtype, retain_metadata=retain_metadata)
        return p.step_resources.prefill_inputs(chunks, sample=True)


def _execute(runtime, pipeline, batch, inputs, report, background=False):
    import torch
    import torch.distributed as dist
    from ember.models.tp_fastpath import add_norm
    p = runtime.prefill
    stream, model = p.stream, p.model
    tokens, positions, slots, rows, _ = inputs
    marks = report['groups']
    events = []
    # The image owns private activation views. The initialization stream must
    # not inherit PrefillOverlap's usual end-of-command dependency until join.
    scope = runtime.overlap.collective.prefill_scope if background else p.output_scope
    with torch.cuda.device(runtime.rank), torch.cuda.stream(stream), torch.inference_mode(), scope():
        # Torch handles are per-thread. Rebind the prefill workspace to the helper
        # handle for this interval only, never allocate a second BLAS scratch.
        workspace = None
        if background and runtime.overlap.blas:
            from ember.resources.blas_workspace import BlasWorkspace
            workspace = BlasWorkspace(runtime.overlap.blas.tensor, stream)

        def wait(end, index):
            start = time.perf_counter()
            pipeline.wait_layer(index, stream)
            recorded = time.perf_counter()
            dist.barrier(runtime.overlap.collective.group)
            marks.append(dict(end=end, wait=start, recorded=recorded, submit=time.perf_counter()))
            e = torch.cuda.Event(enable_timing=True)
            e.record(stream)
            events.append(e)

        def end_group():
            done = torch.cuda.Event(enable_timing=True)
            done.record(stream)
            events.append(done)

        def segments(blocks):
            start = 0
            for j, (end, index) in enumerate(pipeline.cuts):
                if j:
                    end_group()
                    wait(end, index)
                yield from enumerate(blocks[start:end], start)
                start = end

        try:
            first = not marks
            if first:
                wait(*pipeline.cuts[0])
            only_kv = not rows.numel() and model.prefill_kv_only
            hidden = model.model._run(tokens, positions, slots, p.cache, p.attention,
                                      add_norm, only_kv, segments=segments if first else None)
            if first:
                # KV-only stops inside the final block without exhausting the iterator.
                end_group()
            selected = hidden.index_select(0, rows) if rows.numel() else None
            report['submitted'] = time.perf_counter()
            runtime.initial_row.append((*batch, selected))
            if background:
                return events
            stream.synchronize()
            _timings(report, events)
        finally:
            if workspace:
                workspace.close()


def _timings(report, events):
    report['completed'] = time.perf_counter()
    if events:
        for mark, begin, end in zip(report['groups'], events[::2], events[1::2], strict=True):
            mark['gpu_ms'] = begin.elapsed_time(end)
        report['first_chunk_done'] = report['completed']


def join(runtime, pipeline, events):
    report = pipeline.metrics['progressive']
    report['join_begin'] = time.perf_counter()
    report['first_already_done'] = events[-1].query()
    runtime.prefill.stream.synchronize()
    _timings(report, events)


def enqueue_tail(runtime, pipeline, batch):
    import torch
    # All graph planners have released the host metadata packet. Use the
    # same private stream for prior KV writes, COW, plan uploads and compute.
    # No subsequent planner may reuse the packet before join().
    report = pipeline.metrics['progressive']
    report['tail_begin'] = time.perf_counter()
    with torch.cuda.device(runtime.rank):
        inputs = _prepare(runtime.prefill, batch, retain_metadata=True)
        report['tail_plan'] = time.perf_counter()
        _execute(runtime, pipeline, batch, inputs, report, background=True)


def start(runtime, pipeline, message, *, background=False):
    import torch
    from collections import deque

    batches = message['batches']
    if not batches:
        pipeline.metrics['progressive'] = dict(selected=False, reason='no eligible startup iteration')
        return None
    p = runtime.prefill
    if pipeline.cuts[-1][0] != len(p.model.model.blocks):
        raise ValueError('progressive layer count mismatch')
    report = dict(selected=True, begin=time.perf_counter(), groups=[], kv_groups=message['groups'],
                  chunks=[[(c.start,len(c.token_ids),c.sample) for c in batch] for batch,_,_ in batches],
                  copies=sum(len(copies) for _,_,copies in batches),
                  rows=sum(len(c.token_ids) for batch,_,_ in batches for c in batch))
    pipeline.metrics['progressive'] = report
    runtime.initial_row = deque()
    vm = p.cache.virtual
    if message['groups'] > 1:
        vm.update(dict(commit=range(1,message['groups']),release=()))
    p.stream.wait_stream(torch.cuda.current_stream())
    if background:
        from concurrent.futures import ThreadPoolExecutor
        inputs = _prepare(p,batches[0])
        pool = ThreadPoolExecutor(1, thread_name_prefix='initial-prefill')
        future = pool.submit(_execute, runtime,pipeline,batches[0],inputs,report,True)
        pool.shutdown(wait=False)
        return future
    resume(runtime, pipeline, batches)


def resume(runtime, pipeline, batches):
    for batch in batches:
        inputs = _prepare(runtime.prefill,batch)
        _execute(runtime,pipeline,batch,inputs,pipeline.metrics['progressive'])


def run(runtime, pipeline, message):
    start(runtime,pipeline,message)


def project(runtime, command):
    import torch
    chunks, tables, copies, rows = runtime.initial_row.popleft()
    if (tuple(command['chunks']) != chunks or command['block_tables'] != tables
            or command['copies'] != copies or 'decode_plan' in command):
        raise RuntimeError('initial prefill differs from committed scheduler plan')
    if not runtime.initial_row:
        runtime.initial_row = None
    if rows is None:
        return None
    p = runtime.prefill
    with torch.cuda.stream(p.stream), torch.inference_mode(), p.output_scope():
        return p.model._project(rows, p.greedy_output)
