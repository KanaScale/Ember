"""Open-loop replay at a fixed request mix. Times are integer ns on the h20 host."""
from experiments.service_curve import HORIZONS, SECOND, analyze, counts

BASE_SECONDS = HORIZONS[-1]


def rescale(trace, seconds):
    # Preserve prompt identity, ordering, and bursts, including the initial delay.
    return [dict(row, arrival=(row['arrival']*seconds + BASE_SECONDS//2)//BASE_SECONDS)
            for row in trace]


def interval(rows, points, start, stop):
    lo, hi = start*SECOND, stop*SECOND
    cohort = [p for p in points if lo <= p['arrival'] < hi]
    n = stop-start
    output = sum(lo <= t < hi for row in rows for t in row.get('tokens_ns', ()))
    active = sum(max(0,min(hi,p['done'])-max(lo,p['sent'])) for p in points)
    return dict(start=start, stop=stop, **counts(cohort),
                strict_rps=sum(p['strict'] for p in cohort)/n,
                output_tps=output/n, mean_inflight=active/(hi-lo),
                pending_at_end=sum(p['arrival'] < hi <= p['done'] for p in points))


def summarize(rows, seconds):
    measured = analyze(rows)
    points = measured['points']
    # The original report's absolute cutoffs are specific to its 150 s trace.
    measured.pop('checkpoints')
    measured.pop('late')
    measured.update(duration_s=seconds, offered_rps=len(rows)/seconds,
                    drain_s=max(0,measured['last_done']-seconds),
                    fixed=interval(rows, points, 30, 50),
                    tail=interval(rows, points, seconds*3/5, seconds))
    return measured
