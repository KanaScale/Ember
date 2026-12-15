"""First-deployment decode histogram using the CPU scheduler and synthetic lengths."""
from collections import Counter
from math import ceil

from ember.cache.kv_residency import KVResidencyPlan, KVResidencyTracker
from ember.execution.decode_buckets import DecodeBuckets
from ember.scheduling.scheduler import Request, Scheduler

MIB = 1 << 20


def local_weight_bytes(local, tp, shapes):
    from ember.models.tp_fastpath import vocab_partition_width
    h = local.hidden_size
    norms = 2*h + (2*local.head_dim if local.qk_norm else 0)
    layer = sum(k*n for k,n in shapes) + norms
    vocab = vocab_partition_width(local.vocab_size,tp)*h
    return 2*(layer*local.num_hidden_layers + h + vocab*(1 if local.tie_word_embeddings else 2))


def schedule(config, plan, groups, workload, *, observe=None):
    """Repeat an ordered input/output length mix with closed-loop replacement."""
    count,concurrency = workload['requests'],workload['concurrency']
    lengths = workload['lengths']
    if (min(count,concurrency)<1 or not lengths or
            any(min(n,m)<1 or n+m-1>config.max_context for n,m in lengths)):
        raise ValueError('invalid workload size or request lengths')
    scheduler = Scheduler(max_batch=config.max_batch,max_context=config.max_context,
                          block_size=config.block_size,num_blocks=plan.blocks,paged_context=True)
    tracker = KVResidencyTracker(plan.blocks_per_group)
    scheduler.configure_budget(tracker,groups)
    policy = config.schedule
    if policy.graph_policy:
        scheduler.configure_graph_schedule(policy.graph_policy,())
        scheduler.prefix.leaf_candidates = policy.kv_leaf_candidates
    # No wall-clock deadline overrides in a length-only workload.
    options = policy.iteration_options(config.max_batch)
    submitted = completed = mixed_rows = 0
    hist = Counter()
    while completed<count:
        while submitted < min(count,completed+concurrency):
            n,m = lengths[submitted%len(lengths)]
            # Unique first page prevents accidental prefix hits across requests.
            scheduler.submit(Request(str(submitted),(submitted+1,)*n,m))
            submitted += 1
        step = scheduler.plan_iteration(**options)
        tasks = step.decode.tasks
        if not step.token_count:
            raise ValueError('forecast made no progress')
        mixed = bool(tasks and step.prefills and policy.overlap and policy.mixed_forward
                     and all(t.sample for t in tasks))
        if observe is not None:
            observe(step,mixed,submitted)
        if tasks:
            if mixed:
                mixed_rows += len(tasks)
            else:
                hist[len(tasks)] += 1
        scheduler.complete_copies(step.copies)
        completed += len(scheduler.complete(step.decode,{t.request_id:0 for t in tasks if t.sample}))
        for chunk in step.prefills:
            completed += len(scheduler.complete_chunk(chunk,0 if chunk.sample else None))
        tracker.take()
    return hist,mixed_rows


def forecast(config,local,shapes,workload,budget_mib,granularity,*,cost_mib=4):
    if (config.ep_attention_dp or config.attention_tp_size not in (0,config.world_size)
            or not config.elastic_kv or not config.schedule.chunk_size
            or config.schedule.graph_policy not in ('','pack') or config.dtype!='bfloat16'):
        raise ValueError('forecast requires dense TP with budgeted paged KV and chunked prefill')
    block = config.block_size
    blocks = max(config.num_blocks,1+config.max_batch*ceil(config.max_context/block))
    page_bytes = block*local.num_key_value_heads*local.head_dim*2
    plan = KVResidencyPlan(local.num_hidden_layers,blocks,page_bytes,granularity)
    weights = local_weight_bytes(local,config.world_size,shapes)
    reserve = workload['runtime_reserve_mib']*MIB
    if reserve<0 or cost_mib<=0:
        raise ValueError('invalid runtime or graph allowance')
    base = DecodeBuckets.powers(config.max_batch)
    dense = DecodeBuckets.resolve(config.max_batch,'step4')
    # Reserve for all possible additions before fixing capacity. Never count
    # the unused part of the graph allowance twice.
    extra = (len(dense.sizes)-len(base.sizes))*cost_mib*MIB
    free = budget_mib*MIB-weights-reserve
    groups = min(plan.groups,(free-extra)//plan.group_bytes)
    if groups<1:
        raise ValueError('insufficient budget for KV after weights and reserves')
    hist,mixed = schedule(config,plan,groups,workload)
    profile = dict(source='length-forecast',workload=workload,max_batch=config.max_batch,
                   world_size=config.world_size,load_budget_bytes=budget_mib*MIB,
                   weight_bytes=weights,runtime_reserve_bytes=reserve,graph_allowance_bytes=extra,
                   kv_groups=groups,group_bytes=plan.group_bytes,blocks_per_group=plan.blocks_per_group,
                   available_bytes=free-groups*plan.group_bytes,replay_steps=sum(hist.values()),
                   histogram=dict(hist),mixed_decode_rows=mixed)
    return profile,hist
