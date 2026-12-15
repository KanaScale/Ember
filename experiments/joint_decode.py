"""Offline search over physical KV admission thresholds and GEMM-boundary layouts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from math import ceil, isfinite
from pathlib import Path
import sys
from time import perf_counter

from ember.cache.kv_residency import KVResidencyPlan
from ember.distributed.config import ParallelConfig
from ember.execution.decode_buckets import DecodeBuckets
from experiments.decode_forecast import schedule


def calibrate(engine, output):
    """One synthetic prompt on the SAVE engine, timed through token delivery."""
    work = json.loads((output.parent/'probe/selection.json').read_bytes())['profile']['workload']
    length = work['lengths'][0][0]
    engine.tokenizer.eos_token_id = None
    start = perf_counter()
    stream = engine.generate_stream('',17,prompt_token_ids=[7]*length)
    next(stream)
    first = perf_counter()
    count = sum(1 for _ in stream)
    elapsed = perf_counter()-first
    if count!=16:
        raise ValueError('incomplete SAVE timing sample')
    engine.trim_kv_cache()
    (output/'timing.json').write_text(json.dumps(dict(prompt_tokens=length,
        prefill_ms=1000*(first-start),decode_ms=1000*elapsed/count,steps=count)))


def capacities(config, plan, work, limit):
    """Smallest allocation at each distinct FIFO admission threshold."""
    if len(work['lengths'])!=1:
        raise ValueError('admission thresholds require a single request shape')
    prompt,output = work['lengths'][0]
    pages = ceil((prompt+output-1)/config.block_size)
    choices = {limit}
    for width in range(1,min(config.max_batch,work['concurrency'],work['requests'])+1):
        # Padding page plus one transient COW page when a second request arrives.
        required = width*pages+1+int(width>1)
        groups = ceil(required/plan.blocks_per_group)
        if groups>limit or required>plan.blocks:
            break
        choices.add(groups)
    if pages+1>min(plan.blocks,limit*plan.blocks_per_group):
        raise ValueError('no feasible KV capacity')
    return sorted(choices)


def simulate(args):
    cfg,plan,work,groups = args
    tokens = work['requests']*work['lengths'][0][1]
    lo,hi = tokens//4,3*tokens//4
    if not 0<lo<hi:
        raise ValueError('empty steady window')
    total = Counter()
    steady = Counter()
    waiting = Counter()
    drain = Counter()
    emitted = firsts = 0

    def observe(step,mixed,submitted):
        nonlocal emitted,firsts
        tasks = step.decode.tasks
        # A mixed forward pays the prefill path once, with its live decode rows.
        before = emitted
        new = sum(c.sample for c in step.prefills)
        emitted += sum(t.sample for t in tasks)+new
        stats = Counter(context=sum(t.context_length for t in tasks))
        if step.prefills:
            stats['prefill'] = step.token_count if mixed else step.token_count-len(tasks)
            stats['prefill_steps'] = 1
        if tasks and not mixed:
            stats[len(tasks)] = 1
        total.update(stats)
        # Sum of TTFTs = integral of submitted requests still awaiting token 1.
        # The completing step counts, and replacements arrive on the next step.
        pending = submitted-firsts
        if pending:
            for key,value in stats.items():
                waiting[key] += pending*value
        if firsts==work['requests']:
            drain.update(stats)
        firsts += new
        # Both boundaries use the completion timestamp of the containing step.
        if lo<=before<hi:
            steady.update(stats)

    hist,mixed = schedule(cfg,plan,groups,work,observe=observe)
    if emitted!=tokens or firsts!=work['requests'] or not hist:
        raise ValueError('expected a complete workload with decode replays')
    def summary(stats):
        return dict(context=stats['context'],prefill=stats['prefill'],
                    prefill_steps=stats['prefill_steps'],
                    histogram={k:v for k,v in stats.items() if isinstance(k,int)})
    return dict(kv_groups=groups,mixed_rows=mixed,requests=firsts,
                waiting=summary(waiting),drain=summary(drain),
                steady=dict(summary(steady),tokens=hi-lo),batch=dict(summary(total),tokens=tokens))


def duration(stats, table, cost):
    hist = stats['histogram']
    projection = sum(count*cost['gemm_ms'][table[n]] for n,count in hist.items())
    fixed = sum(hist.values())*cost['fixed_ms']
    kv = stats['context']*cost['kv_ms_per_token']
    prefill = stats['prefill']*cost['prefill_ms_per_token']
    ms = projection+fixed+kv+prefill
    if not isfinite(ms) or ms<0:
        raise ValueError('invalid predicted elapsed time')
    return dict(ms=ms,projection_ms=projection,
                fixed_ms=fixed,kv_ms=kv,prefill_ms=prefill)


def score(stats, table, cost):
    result = duration(stats,table,cost)
    if not result['ms']:
        raise ValueError('empty timing window')
    return dict(result,tps=1000*stats['tokens']/result['ms'])


def search(traces, rows, boundaries, cost, available, group_bytes, graph_bytes, reference,
           *,mean_ttft_ms=None):
    base = DecodeBuckets.powers(rows).sizes
    extras = sorted(set(boundaries).union(reference['decode_buckets'])-set(base))
    if min(group_bytes,graph_bytes)<=0:
        raise ValueError('invalid memory cost')
    results = []
    for trace in traces:
        groups = trace['kv_groups']
        free = available-groups*group_bytes
        for n in range(min(len(extras),free//graph_bytes)+1):
            for chosen in combinations(extras,n):
                layout = DecodeBuckets.resolve(rows,sorted((*base,*chosen)))
                results.append(dict(kv_groups=groups,decode_buckets=list(layout.sizes),
                    headroom_bytes=free-n*graph_bytes,
                    steady=score(trace['steady'],layout.lookup,cost),
                    batch=score(trace['batch'],layout.lookup,cost)))
                if mean_ttft_ms is not None:
                    wait = duration(trace['waiting'],layout.lookup,cost)['ms']
                    results[-1].update(mean_ttft_ms=wait/trace['requests'],
                                       drain_ms=duration(trace['drain'],layout.lookup,cost)['ms'])
    if not results:
        raise ValueError('no feasible KV and graph layout')
    results.sort(key=lambda r:(-r['steady']['tps'],-r['batch']['tps'],
                               len(r['decode_buckets']),r['kv_groups']))
    original = next(r for r in results if all(r[k]==v for k,v in reference.items()))
    if mean_ttft_ms is None:
        return dict(winner=results[0],reference=original,candidates=results)
    limit = original['mean_ttft_ms'] if mean_ttft_ms=='auto' else float(mean_ttft_ms)
    if not isfinite(limit) or limit<=0:
        raise ValueError('mean TTFT limit must be finite and positive')
    unconstrained = results[0]
    for r in results:
        r['feasible'] = r['mean_ttft_ms']<=limit
    # Full elapsed time includes ramp, steady and final drain exactly once.
    # Prefer the existing deployment when equal scores give no reason to change.
    results.sort(key=lambda r:(not r['feasible'],-r['batch']['tps'],-r['steady']['tps'],
                               r['mean_ttft_ms'],r is not original,len(r['decode_buckets'])))
    if not results[0]['feasible']:
        best = min(r['mean_ttft_ms'] for r in results)
        raise ValueError(f'no layout meets mean TTFT {limit:g} ms (minimum {best:.3f} ms)')
    return dict(winner=results[0],reference=original,candidates=results,
                unconstrained=unconstrained,mean_ttft_limit_ms=limit,limit_source=mean_ttft_ms,
                feasible_count=sum(r['feasible'] for r in results))


def optimize(root,cfg,memory,*,workers=1,mean_ttft_ms=None):
    started = perf_counter()
    initial = json.loads((root/'probe/selection.json').read_bytes())
    timing = json.loads((root/'save/timing.json').read_bytes())
    config = ParallelConfig(**cfg)
    profile = initial['profile']
    work = profile['workload']
    geometry = memory['geometry']
    plan = KVResidencyPlan(**{k:geometry[k] for k in ('layers','blocks','block_bytes','granularity')})
    # Estimate KV read time at the effective bandwidth of weight reads in B1.
    gemm = {int(b):ms*plan.layers for b,ms in initial['layer_gemm_ms'].items()}
    kv = gemm[1]/profile['weight_bytes']*(2*plan.layers*plan.block_bytes/config.block_size)
    fixed = max(0,timing['decode_ms']-gemm[1]-kv*(timing['prompt_tokens']+timing['steps']/2))
    cost = dict(gemm_ms=gemm,kv_ms_per_token=kv,fixed_ms=fixed,
                prefill_ms_per_token=timing['prefill_ms']/timing['prompt_tokens'])
    binding = memory['binding']
    available = binding['kv_budget_bytes']+memory['headroom_bytes']+initial['estimated_extra_bytes']
    limit = min(available//plan.group_bytes,plan.groups)
    groups = capacities(config,plan,work,limit)
    groups = sorted(set(groups+[binding['kv_group_limit']]))
    args = [(config,plan,work,g) for g in groups]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            traces = list(pool.map(simulate,args))
    else:
        traces = list(map(simulate,args))
    reference = dict(kv_groups=binding['kv_group_limit'],decode_buckets=initial['decode_buckets'])
    result = search(traces,config.max_batch,initial['boundaries'],cost,available,plan.group_bytes,
                    initial['cost_mib']*2**20,reference,mean_ttft_ms=mean_ttft_ms)
    objective = 'batch_output_tokens_per_second' if mean_ttft_ms is not None else 'steady_output_tokens_per_second'
    return dict(result,objective=objective,timing=timing,cost=cost,
                available_bytes=available,traces=traces,seconds=perf_counter()-started)


if __name__=='__main__':
    from experiments.runtime_startup_pipeline_gpu import child
    child(Path(sys.argv[2]),Path(sys.argv[3]),diagnostic=calibrate)
