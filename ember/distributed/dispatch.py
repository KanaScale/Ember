"""The ordered rank command loop. Drain the prior fence before mutating device state."""
import os


def serve(connection, runtime):
    """Bind the active rank resources once per service interval, including reloads."""
    rank, config, lifecycle = runtime.rank, runtime.config, runtime.lifecycle
    group, layout, collective = runtime.group, runtime.layout, runtime.collective
    cache, model, graphs = runtime.cache, runtime.model, runtime.graphs
    execution, prefill, overlap = runtime.execution, runtime.prefill, runtime.overlap
    preparation, geometry, bucket = runtime.preparation, runtime.geometry, runtime.bucket
    capture_observations, bank = runtime.capture_observations, runtime.bank

    import torch
    import torch.distributed as dist
    chunk_calls = ep_local_batches = prefill_batches = prefill_tokens = 0
    command = connection.recv()
    if command.get('op') != 'commit_ready':
        raise RuntimeError("expected full-group readiness commit")
    if config.memory_isolation == 'kv':
        # The coordinator has checked capacity on every rank before commit_ready.
        cache.virtual.update({'commit': range(1, config.load_kv_groups), 'release': []})
    host_cpu = command['host_cpu']
    if host_cpu is not None:
        os.sched_setaffinity(0,{host_cpu})
    dist.barrier(group)
    lifecycle.advance("ready")
    from .worker_pipeline import WorkerPipeline
    pipeline = WorkerPipeline(torch.cuda.Event())
    # Create the event before serving; it is process-local, outside graphs.
    pipeline.event.record(collective.stream)
    pipeline.event.synchronize()
    token_relay = None
    if config.schedule.decode_relay:
        from ember.scheduling.token_relay import TokenRelay
        token_relay = TokenRelay(layout.relay_capacity, rank,
                                 local_slot=(rank//layout.attention_tp)*layout.decode_rows if config.schedule.owner_relay else None)
    prefill_async_submissions = decode_async_submissions = 0
    prefill_sample_submissions = 0
    adapter_replays = adapter_rows = 0
    overlapped_iterations = joined_async_submissions = 0
    mixed_forward_batches = mixed_forward_decode_rows = 0
    mixed_shapes = {}
    trace_shape = os.environ.get('EMBER_MIXED_PLAN_TRACE')
    mixed_plans = []
    probes = None
    if module := os.environ.get("EMBER_WORKER_PROBES"):
        from importlib import import_module
        probes = import_module(module)
        probes.attach(rank, preparation, pipeline, collective.stream)
    connection.send({"rank": rank, "state": lifecycle.state, "host_cpu":host_cpu})
    port = None
    def reply(payload):
        connection.send({**payload, 'completed': completed})
    while True:
        command = connection.recv()
        prepared_decode,prepared_prefill = (preparation.prepare(command,pipeline)
            if preparation is not None and runtime.initial_row is None else (None,None))
        # Drain before VMM updates, attention.plan, shared input/workspace
        # writes, diagnostics, or teardown. Only DMA-safe host input and an
        # inactive prefill planning slot may be prepared before this boundary.
        pipeline.drain()
        completed = token_relay.collect() if token_relay is not None else {}
        if command['op'] in ('close', 'park'):
            if port is not None:
                port.close()
            torch.cuda.synchronize()
            dist.barrier(group)
            if probes and probes.drain(prefill, rank):
                dist.barrier(group)
            lifecycle.advance("drained")
            return command['op']
        if command.get('kv_residency') is not None:
            with torch.cuda.stream(collective.stream):
                cache.virtual.update(command['kv_residency'])
        if command['op']=='kv_move':
            if port is None:
                from ember.cache.transfer_worker import Port
                port = Port()
            moved = sum(port.move(cache,rank,part,collective.stream)
                        for part in command.get('batch',(command,)))
            reply(dict(rank=rank,nbytes=moved))
            continue
        if command['op']=='kv_release':
            if port is not None:
                port.close()
            reply(dict(rank=rank))
            continue
        if command['op']=='kv_finish':
            port.finish()
            reply(dict(rank=rank))
            continue
        if command['op'] in ('kv_residency', 'kv_trim', 'kv_memory'):
            collective.stream.synchronize()
            free, total = torch.cuda.mem_get_info()
            reply({'rank': rank, 'kv_residency': cache.virtual.report() if cache.virtual is not None else None,
                             'device_used': total-free, 'memory': execution.memory_report()})
            continue
        if command["op"] == "execute":
            ticket = command.get('ticket')
            if ticket is not None:
                reply({'queued': True})
            with torch.cuda.stream(collective.stream):
                samples = graphs.execute(command["plan"], use_graph=config.mode != "eager",
                    sample=(rank%layout.attention_tp==0 if layout.private_rows else rank==0),
                    token_relay=token_relay if ticket is not None else None, ticket=ticket,
                    prepared=prepared_decode)
                if graphs.lora_graph is not None and (slots := getattr(command['plan'],'adapter_slots',())):
                    adapter_replays += 1
                    adapter_rows += len(slots)-slots.count(0)
                if ticket is not None:
                    pipeline.submit(collective.stream)
                    decode_async_submissions += 1
            if ticket is None:
                reply({"samples": samples})
        elif command['op'] == 'flush':
            reply({})
        elif command["op"] == "prefill":
            logits = prefill(command["chunk"], command["blocks"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    token = (logits if prefill.greedy_output else logits.argmax()).item()
                else:
                    collective.stream.synchronize()
                    token = None
            chunk_calls += 1
            reply({"token": token})
        elif command["op"] == "prefill_batch":
            chunks = command["chunks"]
            prefill_ticket = command.get('prefill_ticket')
            deferred = prefill_ticket is not None or not any(c.sample for c in chunks)
            joint = 'decode_plan' in command
            if deferred:
                # Accept this ordered command before launching its forward.
                # The coordinator can prepare/send one successor while this
                # worker submits kernels and the GPU executes them.
                reply({"samples": {}, "queued": True})
            with torch.cuda.stream(collective.stream):
                if runtime.initial_row is None:
                    cache.copy_pages(command["copies"])
                if joint:
                    overlap.arm()
                    graphs.execute(command['decode_plan'], use_graph=config.mode != 'eager', sample=rank == 0,
                                   token_relay=token_relay, ticket=command['ticket'],prepared=prepared_decode)
                    decode_async_submissions += 1
                    overlapped_iterations += 1
            ep_local = command.get('ep_local', False)
            ep_local_batches += int(ep_local)
            mixed_decode = command.get('mixed_decode')
            if runtime.initial_row is not None:
                from ember.execution.progressive import project
                logits = project(runtime, command)
            else:
                logits = prefill.batch(chunks, command["block_tables"],prepared=prepared_prefill,
                                       token_relay=token_relay, mixed_decode=mixed_decode, ep_local=ep_local)
            with torch.cuda.stream(collective.stream):
                if prefill_ticket is not None:
                    ids = logits if prefill.greedy_output else logits.argmax(dim=-1)
                    token_relay.capture_rows(ids, tuple(c.request_id for c in chunks if c.sample),
                        prefill_ticket, offset=len(command['decode_plan'].tasks) if joint else 0)
                    prefill_sample_submissions += 1
                if deferred or joint:
                    pipeline.submit(collective.stream)
                if deferred:
                    prefill_async_submissions += 1
                    joined_async_submissions += int(joint)
                    samples = {}
                elif logits is not None and (rank == 0 or ep_local):
                    ids = (logits if prefill.greedy_output else logits.argmax(dim=-1)).cpu().tolist()
                    samples = dict(zip((c.request_id for c in chunks if c.sample), ids))
                else:
                    collective.stream.synchronize()
                    samples = {}
            mixed_rows = len(mixed_decode.tasks) if mixed_decode is not None else 0
            mixed_forward_batches += int(mixed_rows > 0)
            mixed_forward_decode_rows += mixed_rows
            if mixed_rows and prepared_prefill is not None:
                attention, packet, _ = prepared_prefill
                backend = attention.wrapper._backend
                if getattr(attention, 'split_rows', 0):
                    backend = f'{attention.decode_wrapper._backend}+{backend}'
                key = f'{packet[0]}x{len(chunks)}:{backend}'
                shape = mixed_shapes.setdefault(key, [0, 0, 0])
                shape[0] += 1
                shape[1] += mixed_rows
                shape[2] += packet[1]
                if key == trace_shape and rank == 0:
                    mixed_plans.append((list(attention.wrapper._plan_info),
                        [(c.start,len(c.token_ids),c.sample) for c in chunks],mixed_rows))
            chunk_calls += len(chunks) - mixed_rows
            prefill_batches += 1
            prefill_tokens += sum(len(c.token_ids) for c in chunks) - mixed_rows
            if not deferred:
                reply({"samples": samples, "queued": joint})
        elif command['op']=='draft_lookup':
            drafts = None
            if rank==0:
                from ember.sampling.draft_lookup import lookup_batch
                with torch.cuda.stream(collective.stream):
                    drafts = lookup_batch(command['histories'],command['widths'],cache.key.device)
            reply(dict(drafts=drafts))
        elif command['op'] == 'sample_batch':
            from ember.execution.score_rows import score
            with torch.cuda.stream(collective.stream):
                ordinary = command.get('ordinary')
                if ordinary:
                    # The two streams own separate activation and communication
                    # arenas. Publish COW before either of them writes new KV.
                    cache.copy_pages(command['copies'])
                    overlap.arm()
                    entry = graphs.entries[graphs.bucket_rows[len(ordinary.tasks)]]
                    graphs._fill(entry,ordinary)
                    if token_relay is not None:
                        token_relay.resolve_inputs(entry,ordinary)
                    plain = graphs.replay(entry,ordinary)[:len(ordinary.tasks)]
                    overlapped_iterations += 1
                if command.get('adapters'):
                    is_prefill = 'chunks' in command
                    tasks = command['chunks'] if is_prefill else command['plan'].tasks
                    target = prefill.model if is_prefill else graphs.execution.model
                    with bank.route(target,command['adapters'],tasks,is_prefill):
                        values = score(command,rank,cache,graphs,prefill,token_relay)
                else:
                    values = score(command,rank,cache,graphs,prefill,token_relay)
                result = {'verified' if command.get('verify') else 'scores': values}
                if ordinary and rank==0:
                    result['ordinary'] = plain.cpu().tolist()
                reply(result)
        elif command['op'] in ('bind_adapter','unbind_adapter'):
            from ember.weights.batched_lora import AdapterBank
            if bank is None:
                bank = AdapterBank(model,config,rank,{})
            with torch.cuda.stream(collective.stream):
                result = bank.change(model,config,rank,graphs.lora_graph,command)
                collective.stream.synchronize()
            reply(result)
        elif command['op'] == 'stage_image':
            from ember.models.visual_tokens import stage
            torch.cuda.synchronize()
            reply(dict(rows=stage(model, command['features'], command['offset'])))
        elif command['op'] == 'set_lora':
            from ember.weights.lora import activate
            torch.cuda.synchronize()
            reply(activate(model, config, rank, command['adapter']))
        elif command["op"] == "prefill_numerics":
            from ember.diagnostics.prefill import check
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(check(model, cache, prefill, collective, command["tokens"],
                                      graphs, command.get("forced"), command.get("dump")))
        elif command["op"] == "diagnose_decode":
            from ember.diagnostics.decode import worker_diagnosis
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(worker_diagnosis(command, rank, graphs, cache, collective, prefill, probes))
        elif command["op"] == "resource_audit":
            from ember.diagnostics.resources import audit_worker
            reply(audit_worker(graphs, prefill, poison=command.get('poison', False)))
        elif command["op"] == "stats":
            reply({"rank": rank, "state": lifecycle.state,
                             "capture_calls": graphs.capture_calls,
                             "cuda_capture_calls": capture_observations["calls"],
                             "graph_replay_buckets": graphs.graph_replay_buckets,
                             "lora_replays": adapter_replays, "lora_rows": adapter_rows,
                             "score_replays": graphs.score_replays,
                             "decode_plan_reuses": execution.plan_reuses,
                             "eager_batch_sizes": graphs.eager_batch_sizes,
                             "live_kv_plans": {b:p.calls for b,p in execution.live_kv.items()},
                             "chunk_prefill_calls": chunk_calls,
                             "prefill_batch_calls": prefill_batches,
                             "ep_local_prefill_batches": ep_local_batches,
                             "prefill_tokens": prefill_tokens,
                             "overlapped_iterations": overlapped_iterations,
                             "joined_async_submissions": joined_async_submissions,
                             "mixed_forward_batches": mixed_forward_batches,
                             "mixed_forward_decode_rows": mixed_forward_decode_rows,
                             "mixed_shapes": mixed_shapes,
                             "mixed_plans": mixed_plans,
                             "prefill_graphs": prefill.graphs.report() if prefill.graphs is not None else None,
                             "worker_preparation": preparation.report() if preparation is not None else None,
                             "prefill_async_submissions": prefill_async_submissions,
                             "prefill_sample_submissions": prefill_sample_submissions,
                             "decode_async_submissions": decode_async_submissions,
                             "command_completion_fences": pipeline.fences,
                             "device_token_copies": token_relay.copied_tokens if token_relay is not None else 0,
                             "device_token_copy_segments": token_relay.copy_segments if token_relay is not None else 0,
                             "allocated_bytes": torch.cuda.memory_allocated(),
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "kv_residency": cache.virtual.report() if cache.virtual is not None else None,
                             "lifecycle": lifecycle.history})
        elif command["op"] == "validate":
            from ember.diagnostics.validation import validate
            reply(validate(command, rank, graphs, cache, collective, execution, layout,
                           geometry, bucket, probes))
        elif command["op"] == "teacher":
            from ember.diagnostics.validation import teacher
            reply(teacher(command, rank, config, graphs, cache, collective, execution,
                          model, prefill, geometry, probes))
        else:
            raise ValueError("unknown worker operation")
