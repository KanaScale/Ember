"""Offline selection for SAVE from one replica's budgeted LOAD evidence."""
import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path

from ember.execution.decode_buckets import DecodeBuckets


def replay_histogram(planned, replayed, source):
    """Assign each observed replay to the largest compatible planned batch.

    Planned steps include mixed forwards. Within one old bucket, the savings
    from a denser grid decrease with live rows. Taking the largest rows first
    gives a lower bound on total rows saved without assuming which steps replayed.
    """
    remaining = dict(replayed)
    pure = {}
    for rows, count in sorted(planned.items(), reverse=True):
        bucket = source.lookup[rows]
        keep = min(count, remaining.get(bucket, 0))
        if keep:
            pure[rows] = keep
            remaining[bucket] -= keep
    if any(remaining.values()):
        raise ValueError('replay counts do not match the source layout and planned rows')
    return pure


def select(rows, hist, *, available_bytes, cost_bytes, min_fraction=0.01):
    """Greedily reduce padded rows, recomputing the marginal gain after each pick."""
    if cost_bytes <= 0 or not 0 <= min_fraction <= 1 or available_bytes < 0:
        raise ValueError('invalid cost, threshold or insufficient space for the original KV groups')
    base = DecodeBuckets.powers(rows).sizes
    choices = DecodeBuckets.resolve(rows, 'step4').sizes
    capacity = available_bytes // cost_bytes
    chosen = list(base)
    initial = sum(base[bisect_left(base, n)] * count for n, count in hist.items())
    picks = []
    while True:
        # Only rows in (previous bucket, candidate] move to the proposed graph.
        gains = {}
        for size in choices:
            if size in chosen:
                continue
            i = bisect_left(chosen, size)
            affected = sum(count for n,count in hist.items() if chosen[i-1] < n <= size)
            gains[size] = affected * (chosen[i] - size)
        best = max(gains, key=gains.get, default=None)
        if not best or not gains[best] or gains[best] < min_fraction * initial:
            stop = 'coverage'
            break
        if len(picks) == capacity:
            stop = 'memory'
            break
        picks.append(dict(bucket=best, saved_rows=gains[best]))
        chosen.insert(bisect_left(chosen, best), best)
    return dict(decode_buckets=chosen, picks=picks, stop=stop,
                original_rows=initial, saved_rows=sum(p['saved_rows'] for p in picks),
                available_bytes=available_bytes, cost_bytes=cost_bytes, min_fraction=min_fraction)


def load_profile(path, budget_mib=None):
    raw = path.read_bytes()
    execution = json.loads(raw)['execution']
    first = execution['rank_startup'][0]
    config = first['compatibility']['configuration']
    rows = config['max_batch']
    source = (DecodeBuckets.resolve(rows, config['decode_buckets']) if 'decode_buckets' in config
              else DecodeBuckets.powers(rows))
    ranks = execution['rank_final']
    if config.get('ep_attention_dp') or any(
            r['graph_replay_buckets'] != ranks[0]['graph_replay_buckets'] for r in ranks):
        raise ValueError('owner-local graphs need a local row histogram')
    def counts(data):
        return {int(k):v for k,v in data.items()}
    hist = replay_histogram(counts(execution['planned_batch_sizes']),
                            counts(ranks[0]['graph_replay_buckets']), source)
    budget = execution['memory_budget']
    limit = budget['device_budget_bytes'] if budget_mib is None else budget_mib * 2**20
    # Preserve every physical KV group, including the padding group, on every rank.
    non_kv = max(budget['rank_non_kv_bytes'])
    headroom = limit - non_kv - budget['kv_budget_bytes']
    profile = dict(source=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                  source_buckets=list(source.sizes), max_batch=rows,
                  world_size=config['world_size'], kv_groups=budget['kv_group_limit'],
                  load_budget_bytes=limit, non_kv_bytes=non_kv, replay_steps=sum(hist.values()),
                  available_bytes=headroom)
    return profile, hist, execution['rank_startup']


def plan(path, *, cost_mib, budget_mib=None, min_fraction=0.01):
    profile, hist, _ = load_profile(path, budget_mib)
    result = select(profile['max_batch'], hist, available_bytes=profile['available_bytes'],
                    cost_bytes=cost_mib * 2**20, min_fraction=min_fraction)
    result.update(profile)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path, help='LOAD evidence/final.json')
    parser.add_argument('--cost-mib', type=int, required=True, help='estimated MiB per extra graph per rank')
    parser.add_argument('--budget-mib', type=int, help='internal LOAD budget per rank')
    parser.add_argument('--min-fraction', type=float, default=0.01)
    args = parser.parse_args()
    print(json.dumps(plan(args.profile, cost_mib=args.cost_mib, budget_mib=args.budget_mib,
                          min_fraction=args.min_fraction), indent=2))
