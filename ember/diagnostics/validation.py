"""Replay and teacher checks only run after draining the worker pipeline."""
import torch


def validate(command, rank, graphs, cache, collective, execution, layout, geometry, bucket, probes):
    import hashlib
    from ember.scheduling.scheduler import StepPlan, TokenTask
    checks = []
    traffic = {}
    with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
            range((bucket + geometry.block_size - 1) // geometry.block_size)):
        for size, entry in graphs.entries.items():
            # Idle-only validation owns and clears the entire KV store.
            if size > geometry.total_slots:
                raise ValueError("diagnostic bucket exceeds KV capacity")
            offset = (getattr(collective,'attention_owner',0)*size if layout.private_rows else 0)
            plan = StepPlan(tuple(TokenTask(str(row), offset + row + 1, 0, row,
                                           (row,), 1, True) for row in range(size)))
            graphs._fill(entry, plan)
            entry.output.fill_(-1 if execution.greedy_output else float("nan"))
            entry.graph.replay()
            actual = entry.output.clone()
            if command.get('owner_trace') and size==layout.decode_rows:
                with probes.trace_owner_rows(collective,traffic):
                    expected = graphs._forward(entry,logits_required=True)
            else:
                expected = graphs._forward(entry, logits_required=True)
            if execution.greedy_output:
                expected = expected.argmax(dim=-1)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(actual).all()):
                raise AssertionError("graph did not overwrite finite logits")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            checks.append({"batch": size, "max_absolute_error": (actual-expected).abs().max().item(),
                           ('token_ids_sha256' if execution.greedy_output else 'logits_sha256'): hashlib.sha256(
                               actual.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()})
        cache.zero()
        torch.cuda.synchronize()
    return dict(rank=rank, graphs=checks, traffic=traffic) if traffic else {"rank":rank,"graphs":checks}


def teacher(command, rank, config, graphs, cache, collective, execution, model, prefill, geometry, probes):
    from ember.scheduling.scheduler import StepPlan, TokenTask
    if len(command["tokens"]) + config.block_size > geometry.total_slots:
        raise ValueError("diagnostic context exceeds KV storage")
    if command.get('bucket_probe'):
        with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
                range(1+(len(command['tokens'])+geometry.block_size-1)//geometry.block_size)):
            result = probes.bucket_probe(graphs,cache,command['tokens'],config.block_size)
        return result
    entry = graphs.entries[1]
    from contextlib import nullcontext
    trace = nullcontext()
    if command.get('precision_trace'):
        trace = probes.precision_trace(model,collective,command['precision_trace'])
    if command.get('expert_trace'):
        from ember.execution.expert_trace import measure
        trace = measure(model,collective)
    with torch.cuda.stream(collective.stream), torch.inference_mode(), trace as info, cache.diagnostic_blocks(
            range(1 + (len(command['tokens']) + geometry.block_size - 1) // geometry.block_size)):
        cache.zero()
        chunk_size = command.get("chunk_size", 0)
        if chunk_size:
            from ember.scheduling.scheduler import ChunkPlan
            tokens = command["tokens"]
            slots = tuple(range(config.block_size, config.block_size + len(tokens)))
            blocks = tuple(range(1, 1 + (len(tokens) + config.block_size - 1) // config.block_size))
            for start in range(0, len(tokens), chunk_size):
                end = min(start + chunk_size, len(tokens))
                output = prefill(ChunkPlan("teacher", start, tuple(tokens[start:end]),
                    slots[start:end], slots[:start], end == len(tokens)), blocks, logits_required=True)
                collective.stream.synchronize()
            output = output.unsqueeze(0)
        else:
            for position, token in enumerate(command["tokens"]):
                slots = tuple(range(config.block_size, config.block_size + position + 1))
                plan = StepPlan((TokenTask("teacher", token, position, slots[-1], slots, position + 1, False),))
                graphs._fill(entry, plan)
                if config.mode == "eager" or execution.greedy_output or command.get('precision_trace'):
                    output = graphs._forward(entry, logits_required=True)
                else:
                    entry.graph.replay()
                    output = entry.output
        logits = output[0].float().cpu().tolist()
        cache.zero()
        torch.cuda.synchronize()
    return {"rank": rank, "logits": logits} if info is None else dict(rank=rank,**info)
