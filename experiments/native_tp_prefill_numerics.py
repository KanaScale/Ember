"""Worker-side full-logit/KV batch versus serial teacher-forced comparison."""
def check(model, cache, prefill, collective, token_lists, graphs, forced=None, dump=None):
    if isinstance(forced, dict):
        return workload_check(model, cache, prefill, collective, token_lists, graphs,
            forced['targets'], dump, capture_step=forced['capture_step'])
    if forced is not None:
        return workload_check(model, cache, prefill, collective, token_lists, graphs, forced, dump)
    import torch
    from ember.scheduling.scheduler import ChunkPlan
    page = cache.geometry.block_size
    chunks, seeds, tables, all_slots = [], [], [], []
    next_block = 1
    for i, ids in enumerate(token_lists):
        count = (len(ids) + page - 1) // page
        blocks = tuple(range(next_block, next_block + count))
        next_block += count
        slots = tuple(blocks[p // page] * page + p % page for p in range(count * page))
        start = min(i * 3, len(ids) - 1)
        seeds.append(ChunkPlan(str(i), 0, tuple(ids[:start]), slots[:start], (), False))
        chunks.append(ChunkPlan(str(i), start, tuple(ids[start:]), slots[start:len(ids)], slots[:start], True))
        tables.append(blocks)
        all_slots.append(slots)
    assert next_block <= cache.geometry.blocks
    def seed():
        cache.key.zero_()
        cache.value.zero_()
        for chunk, blocks in zip(seeds, tables):
            if chunk.token_ids:
                prefill(chunk, blocks, logits_required=True)
    def metrics(actual, reference):
        difference = actual.float()-reference.float()
        return {'nrmse': float(difference.square().mean().sqrt()/reference.float().square().mean().sqrt()),
                'max_absolute_error': float(difference.abs().max())}
    with torch.cuda.stream(collective.stream), torch.inference_mode():
        seed()
        reference = torch.stack([prefill(c, b, logits_required=True).clone()
                                 for c, b in zip(chunks, tables)]).float()
        reference_kv = [cache.key.clone(), cache.value.clone()]
        reference_steps = [reference]
        seed()
        actual = prefill.batch(chunks, tables, logits_required=True).float()
        kv = [metrics(a,b) for a,b in zip((cache.key,cache.value),reference_kv)]
        actual_steps = [actual]
        records = []
        for step, (a,b) in enumerate(zip(actual_steps,reference_steps)):
            for row in range(len(chunks)):
                av, ai = a[row].topk(5)
                bv, bi = b[row].topk(5)
                record = dict(step=step, request=row, **metrics(a[row],b[row]),
                    actual_ids=ai.cpu().tolist(), reference_ids=bi.cpu().tolist(),
                    actual_scores=av.cpu().tolist(), reference_scores=bv.cpu().tolist(),
                    reference_margin=float(bv[0]-bv[1]))
                records.append(record)
        if dump is not None and collective.rank == 0:
            torch.save({'serial':torch.stack(reference_steps).cpu(),
                        'batch':torch.stack(actual_steps).cpu()}, dump)
        cache.key.zero_()
        cache.value.zero_()
        collective.stream.synchronize()
    return {'kv':kv, 'logits': records}


def workload_check(model, cache, prefill, collective, token_lists, graphs, targets, dump, *, capture_step=None):
    import torch
    from ember.scheduling.scheduler import Scheduler, Request, StepPlan
    config = prefill.config
    reports = {}
    def execute(batched):
        scheduler = Scheduler(max_batch=config.max_batch, max_context=config.max_context,
                              block_size=config.block_size, num_blocks=cache.geometry.blocks)
        for i, tokens in enumerate(token_lists):
            scheduler.submit(Request(str(i), tuple(tokens), len(targets[i])))
        cache.key.zero_()
        cache.value.zero_()
        steps = len(targets[0]) if capture_step is None else 1
        outputs = [[None]*len(token_lists) for _ in range(steps)] if collective.rank == 0 else None
        def record(request_id, logits):
            i = int(request_id)
            step = len(scheduler.get(request_id).generated)
            if outputs is not None and (capture_step is None or step == capture_step):
                outputs[step if capture_step is None else 0][i] = logits.float().cpu()
            return targets[i][step]
        while scheduler.has_work:
            plan = scheduler.plan_iteration(token_budget=config.max_batch+config.prefill_chunk_size,
                                            chunk_size=config.prefill_chunk_size)
            cache.copy_pages(plan.copies)
            collective.stream.synchronize()
            scheduler.complete_copies(plan.copies)
            if plan.decode.tasks:
                entry = graphs.entries[1 << (len(plan.decode.tasks)-1).bit_length()]
                graphs._fill(entry, plan.decode)
                if graphs.execution.greedy_output:
                    output = graphs._forward(entry, logits_required=True)
                else:
                    entry.graph.replay()
                    output = entry.output
                samples = {task.request_id:record(task.request_id,output[row])
                           for row,task in enumerate(plan.decode.tasks) if task.sample}
                collective.stream.synchronize()
                scheduler.complete(plan.decode,samples)
            if plan.prefills:
                tables = [scheduler.get(c.request_id).blocks for c in plan.prefills]
                if batched:
                    logits = prefill.batch(plan.prefills,tables,logits_required=True)
                    sampled = [c for c in plan.prefills if c.sample]
                    samples = {c.request_id:record(c.request_id,logits[row]) for row,c in enumerate(sampled)}
                    collective.stream.synchronize()
                    for c in plan.prefills:
                        scheduler.complete_chunk(c,samples.get(c.request_id))
                else:
                    for c,b in zip(plan.prefills,tables):
                        logits = prefill(c,b,logits_required=True)
                        token = record(c.request_id,logits) if c.sample else None
                        collective.stream.synchronize()
                        scheduler.complete_chunk(c,token)
        scheduler.prefix.clear()
        assert scheduler.blocks.free_count == cache.geometry.blocks - 1
        reports['batch' if batched else 'serial'] = dict(preemptions=scheduler.preemptions,
            cow_copies=scheduler.cow_copies,prefix_hits=scheduler.prefix.hits)
        return torch.stack([torch.stack(step) for step in outputs]) if outputs is not None else None
    with torch.cuda.stream(collective.stream), torch.inference_mode():
        reference = execute(False) if capture_step is None else None
        actual = execute(True)
        cache.key.zero_()
        cache.value.zero_()
        collective.stream.synchronize()
    if collective.rank != 0:
        return {}
    if dump:
        torch.save({'serial':reference,'batch':actual},dump)
    if capture_step is not None:
        scores, ids = actual[0].topk(2, dim=-1)
        return {'scheduling': reports, 'top2_ids': ids.tolist(), 'top2_scores': scores.tolist()}
    difference = actual-reference
    return {'scheduling':reports,'nrmse':float(difference.square().mean().sqrt()/reference.square().mean().sqrt()),
            'max_abs':float(difference.abs().max()),
            'argmax_mismatches':(actual.argmax(-1)!=reference.argmax(-1)).nonzero().tolist()}
