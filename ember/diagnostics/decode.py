"""On-device decode diagnostics for an idle worker."""
import time


def worker_diagnosis(command, rank, graphs, cache, collective, prefill, probes=None):
    if command.get('curve'):
        return probes.measure_worker(command, rank, graphs, cache, prefill)
    import torch
    import torch.distributed as dist
    from ember.scheduling.scheduler import ChunkPlan, StepPlan, TokenTask
    tokens, continuation = command['tokens'], command['continuation']
    page = cache.geometry.block_size
    slots = tuple(range(page, page + len(tokens)))
    blocks = tuple(range(1, 1 + (len(tokens) + len(continuation) + page - 1) // page))
    rows = []
    entry = graphs.entries[1]
    with torch.cuda.stream(collective.stream), torch.inference_mode():
        cache.key.zero_()
        cache.value.zero_()
        prefill(ChunkPlan('diagnosis', 0, tuple(tokens), slots, (), True), blocks)
        collective.stream.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if command.get('nsight'):
            torch.cuda.cudart().cudaProfilerStart()
        graphs.profile = True
        for offset, token in enumerate(continuation):
            position = len(tokens) + offset
            context = tuple(range(page, page + position + 1))
            plan = StepPlan((TokenTask('diagnosis', token, position, context[-1], context, position + 1, True),))
            torch.cuda.nvtx.range_push('decode-step')
            before = time.perf_counter()
            plan_before = graphs.plan_seconds
            graphs._fill(entry, plan, track_copy=False)
            filled = time.perf_counter()
            start.record()
            entry.graph.replay()
            end.record()
            launched = time.perf_counter()
            sample = (entry.output if graphs.execution.greedy_output else
                      entry.output.argmax(-1)).cpu().tolist()
            finished = time.perf_counter()
            rows.append(dict(fill_ms=(filled-before)*1000, plan_ms=(graphs.plan_seconds-plan_before)*1000,
                             launch_ms=(launched-filled)*1000, gpu_ms=start.elapsed_time(end),
                             sample_sync_ms=(finished-launched)*1000, total_ms=(finished-before)*1000,
                             sample=sample))
            torch.cuda.nvtx.range_pop()
        graphs.profile = False
        if command.get('nsight'):
            torch.cuda.cudart().cudaProfilerStop()
        cache.key.zero_()
        cache.value.zero_()
        collective.stream.synchronize()
    return {'rank': rank, 'steps': rows}
