"""CPU study of staggered KV lifetimes with the existing paged scheduler and token relay."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from ember.cache.kv_residency import KVResidencyTracker
from ember.distributed.config import ParallelConfig
from ember.execution.decode_buckets import DecodeBuckets
from ember.scheduling.scheduler import Request, Scheduler, StepPlan
from experiments.joint_decode import duration


def replay(cfg, geometry, work, groups, *, stagger, lifetime):
    """A client joins once, then replaces its request on each resolved completion."""
    sc = Scheduler(max_batch=cfg.max_batch,max_context=cfg.max_context,block_size=cfg.block_size,
             num_blocks=geometry['blocks'],paged_context=True)
    tracker = KVResidencyTracker(geometry['blocks_per_group'])
    sc.configure_budget(tracker,groups,lifetime=lifetime)
    p = cfg.schedule
    opts = p.iteration_options(cfg.max_batch)
    if not (p.mixed_forward and p.overlap and p.prefill_relay and p.decode_relay
            and not p.owner_relay and p.graph_policy=='pack'
            and p.batch_token_budget>=cfg.max_batch and len(work['lengths'])==1):
        raise ValueError('expected packed, decode-first token relay and one workload shape')
    sc.configure_graph_schedule(p.graph_policy,())
    sc.prefix.leaf_candidates = p.kv_leaf_candidates
    count,clients = work['requests'],work['concurrency']
    (prompt,output), = work['lengths']
    submitted = done = step = peak_groups = peak_pages = 0
    prev = StepPlan(())
    active,hist,mixed = Counter(),Counter(),Counter()
    admitted,first = {},{}
    context = prefill = 0
    while done<count:
        joined = min(clients,1+step*clients//output) if stagger else clients
        while submitted<min(count,done+joined):
            sc.submit(Request(str(submitted),(submitted+1,)*prompt,output))
            submitted += 1
        it = sc.plan_iteration(**opts)
        dec = it.decode.tasks
        if not it.token_count and not prev.tasks:
            raise ValueError('no work ready in this fixed-backlog experiment')
        for k,r in sc._active.items():
            admitted.setdefault(k,step)
            if r.generated and len(r.generated)<r.max_new_tokens:
                assert r.processed==prompt+len(r.generated)-1
        assert len(dec)==sum(0<len(r.generated)<output for r in sc._active.values())
        active[len(sc._active)] += 1
        if dec:
            (mixed if it.prefills else hist)[len(dec)] += 1
        context += sum(t.context_length for t in dec)
        if it.prefills:
            prefill += it.token_count
        if any(c.sample for c in it.prefills):
            tracker.reserve(sc.decode_lookahead_groups())
        tracker.take()
        pages = sum(len(r.blocks) for r in sc._active.values())
        peak_pages = max(peak_pages,pages)
        peak_groups = max(peak_groups,len(tracker.mapped))
        assert pages<=sc.blocks.physical_capacity and peak_groups<=groups
        # DistributedEngine._rpc resolves the previous ticket *after* planning
        # and sending this step. Submit the new token futures only afterwards.
        if prev.tasks:
            _,retired = sc.resolve_decode(prev,{t.request_id:0 for t in prev.tasks})
            done += len(retired)
        sc.complete_copies(it.copies)
        de = sc.submit_decode(it.decode,step)
        for c in it.prefills:
            if c.sample:
                first[c.request_id] = step
            else:
                sc.complete_chunk(c,None)
        pf = sc.submit_prefill(it.prefills,step,offset=len(dec))
        prev = StepPlan(de.tasks+pf.tasks)
        step += 1
    assert not sc.preemptions and not sc.cow_copies and not sc.prefix.hit_tokens
    assert done==len(first)==len(admitted)==count and not sc.has_work
    assert sum(n*c for n,c in (hist+mixed).items())==done*(output-1)
    assert prefill==prompt*count+sum(n*c for n,c in mixed.items())
    return dict(steps=step,peak_groups=peak_groups,peak_pages=peak_pages,preemptions=sc.preemptions,
                extra=sc.lifetime_admissions,active=active,histogram=hist,mixed=mixed,
                context=context,prefill=prefill,admitted=admitted,first=first)


def estimate(trace, rows, buckets, cost):
    lookup = DecodeBuckets.resolve(rows,buckets).lookup
    replay = Counter()
    for n,c in trace['histogram'].items():
        replay[lookup[n]] += c
    padded = sum((lookup[n]-n)*c for n,c in trace['histogram'].items())
    return dict(buckets=buckets,replays=replay,padding=padded,**duration(trace,lookup,cost))


def main():
    root = Path('experiments/runs/joint-decode-20261214')
    inputs = ['save/config.json','memory-plan.json','probe/selection.json','joint.json']
    cfg,memory,probe,joint = [json.loads((root/f).read_bytes()) for f in inputs]
    cfg = ParallelConfig(**cfg)
    geometry = memory['geometry']
    groups = memory['binding']['kv_group_limit']
    work = probe['profile']['workload']
    cost = dict(joint['cost'],gemm_ms={int(k):v for k,v in joint['cost']['gemm_ms'].items()})
    original = list(cfg.decode_plan.sizes)
    # Price one additional GEMM boundary using existing SAVE samples only.
    extra, = set(probe['boundaries'])-set(original)
    assert memory['headroom_bytes']>=probe['cost_mib']*2**20
    paths = [root/f for f in inputs]+[Path(__file__),Path('ember/scheduling/scheduler.py'),
             Path('experiments/joint_decode.py'),Path('ember/cache/kv_page_pool.py')]
    result = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  hashes={str(f):sha256(f.read_bytes()).hexdigest() for f in paths},
                  groups=groups,work=work,geometry=geometry)
    for stagger in (False,True):
        pair = {}
        for lifetime in (False,True):
            trace = replay(cfg,geometry,work,groups,stagger=stagger,lifetime=lifetime)
            base = estimate(trace,cfg.max_batch,original,cost)
            alt = estimate(trace,cfg.max_batch,sorted([*original,extra]),cost)
            trace.update(original=base,with_extra=alt)
            pair['LifetimeScheduler' if lifetime else 'Scheduler'] = trace
            print(stagger,lifetime,trace['peak_pages'],trace['peak_groups'],trace['extra'],
                  max(trace['active']),max(trace['histogram']+trace['mixed']),
                  sum(trace['histogram'].values()),sum(trace['mixed'].values()),
                  base['padding'],round(base['ms'],2),alt['padding'],round(alt['ms'],2))
        result['stagger' if stagger else 'burst'] = pair
    target = Path('experiments/results/lifetime-service-20261214')
    target.mkdir(exist_ok=True)
    (target/'analysis.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
