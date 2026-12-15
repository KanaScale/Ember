"""Select a smaller SAVE layout using a dense archive and fixed-live LOAD probes."""
from collections import Counter
import hashlib
import json
import math
from statistics import median

from ember.execution.decode_buckets import DecodeBuckets
from experiments.plan_decode_buckets import load_profile


def projection_counts(nodes):
    # Ignore the once-per-graph vocabulary head. No architecture-specific tile names.
    names = Counter(node.get('params', {}).get('function_name', '') for node in nodes)
    repeated = Counter({k:v for k,v in names.items() if k.startswith('nvjet_') and v>1})
    if not repeated:
        raise ValueError('no repeated nvjet projections in decode graph')
    return repeated


def transitions(signatures):
    """Fraction of repeated GEMM launches changing across consecutive saved shapes."""
    sizes = sorted(signatures)
    changes = {}
    for left,right in zip(sizes,sizes[1:]):
        a,b = signatures[left],signatures[right]
        changes[left] = 1 - sum((a & b).values()) / max(sum(a.values()),sum(b.values()))
    return changes


def probes(profile_path, archive, *, cost_mib=4, min_share=.01, budget_mib=None):
    profile,hist,workers = load_profile(profile_path, budget_mib)
    if profile['available_bytes']<0 or cost_mib<=0 or not 0<=min_share<=1:
        raise ValueError('invalid budget or frequency cutoff')
    raw = (archive/'complete.json').read_bytes()
    ranks = json.loads(raw)['ranks']
    sizes = profile['source_buckets']
    if len(ranks)!=len(workers) or len(ranks)!=profile['world_size']:
        raise ValueError('rank count mismatch')
    changes = {}
    graph_hash = hashlib.sha256()
    for i,(saved,worker) in enumerate(zip(ranks,workers)):
        if (saved['rank']!=i or saved['compatibility']!=worker['compatibility']
                or saved['stages']['decode_buckets']!=sizes):
            raise ValueError('profile and source archive must describe the same deployment')
        signatures = {}
        for j,b in enumerate(sizes):
            blob = (archive/f'rank_{i}/graph_{j}_decode_{b}.json').read_bytes()
            graph_hash.update(blob)
            signatures[b] = projection_counts(json.loads(blob)['nodes'])
        for b,value in transitions(signatures).items():
            changes[b] = max(changes.get(b,0),value)
    boundaries,hot = candidates(profile,hist,changes,min_share)
    base = DecodeBuckets.powers(profile['max_batch'])
    dense = DecodeBuckets.resolve(profile['max_batch'],sizes)
    pairs = sorted({(n,b) for n in hot for b in [dense.lookup[n],base.lookup[n],*boundaries]
                    if n<=b<=base.lookup[n]})
    return dict(profile=profile,archive=str(archive),archive_sha256=hashlib.sha256(raw).hexdigest(),
                graphs_sha256=graph_hash.hexdigest(),changes=changes,boundaries=boundaries,
                min_share=min_share,hot=hot,pairs=pairs,cost_bytes=cost_mib*2**20)


def candidates(profile,hist,changes,min_share):
    base = DecodeBuckets.powers(profile['max_batch'])
    boundaries = [b for b,v in changes.items() if v>=.5 and b not in base.sizes]
    # Calibrate only frequent live batches whose route could actually change.
    hot = {n:c for n,c in hist.items() if c>=profile['replay_steps']*min_share
           and any(n<=b<base.lookup[n] for b in boundaries)}
    return boundaries,hot


def choose(rows, hot, boundaries, times, *, available_bytes, cost_bytes, tolerance=.005):
    """Minimize weighted ms for each graph count, enforcing the ceiling lookup."""
    if available_bytes<0 or cost_bytes<=0 or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError('invalid planning limits')
    base = DecodeBuckets.powers(rows)
    extra = {b for b in boundaries if any(n<=b<base.lookup[n] for n in hot)}
    capacity = min(len(extra),available_bytes//cost_bytes)
    # Last selected bucket -> extra graph count -> (time, layout).
    # A mandatory power of two cannot be skipped by a transition.
    states = {0:{0:(0.,[])}}
    for b in sorted(extra.union(base.sizes)):
        next_states = {}
        for left,options in states.items():
            ms = sum(c*times[n,b] for n,c in hot.items() if left<n<=b)
            for count,(cost,sizes) in options.items():
                used = count + int(b in extra)
                if used<=capacity:
                    value = (cost+ms,sizes+[b])
                    next_states[used] = min(value,next_states.get(used,value))
        if b in base.sizes:
            states.clear()
        states[b] = next_states
    frontier = states[base.sizes[-1]]
    best = min(cost for cost,_ in frontier.values())
    count = min(k for k,(cost,_) in frontier.items() if cost<=best*(1+tolerance))
    cost,sizes = frontier[count]
    return dict(decode_buckets=sizes,extra_graphs=count,estimated_extra_bytes=count*cost_bytes,
                tolerance=tolerance,weighted_ms=cost,frontier=[
                    dict(extra=k,weighted_ms=t,layout=s) for k,(t,s) in sorted(frontier.items())])


def select(spec, events, tolerance=.005):
    ranks = sorted(events['ranks'],key=lambda r:r['rank'])
    profile = spec['profile']
    if [r['rank'] for r in ranks]!=list(range(profile['world_size'])):
        raise ValueError('incomplete rank timings')
    times = {}
    for i,(n,b) in enumerate(spec['pairs']):
        samples = [r['samples'][i] for r in ranks]
        for s in samples:
            if ((s['live'],s['bucket'])!=(n,b) or s['output']!=[events['expected']]*n
                    or len(s['ms'])!=8 or not all(math.isfinite(t) and t>0 for t in s['ms'])):
                raise ValueError('invalid fixed-live measurement')
        times[n,b] = median(map(max,zip(*(s['ms'] for s in samples))))
    hot = {int(k):v for k,v in spec['hot'].items()}
    result = choose(profile['max_batch'],hot,spec['boundaries'],times,
                    available_bytes=profile['available_bytes'],cost_bytes=spec['cost_bytes'],
                    tolerance=tolerance)
    dense = DecodeBuckets.resolve(profile['max_batch'],profile['source_buckets'])
    result.update(dense_ms=sum(c*times[n,dense.lookup[n]] for n,c in hot.items()),
                  measurements=[dict(live=n,bucket=b,ms=t) for (n,b),t in times.items()],
                  length=events['length'])
    return result
