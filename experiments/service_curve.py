"""P0-3. All times are integer ns from just before Popen, including upstream waiting."""
from collections import Counter

SECOND = 10**9
LIMITS_MS = dict(ttft=2000, tpot=30, max_itl=100)
HORIZONS = (15, 30, 60, 90, 120, 150)
WINDOW = (90, 150)


def classify(row):
    if row.get('error'):
        return dict(valid=False, basic=False, strict=False)
    times = row['tokens_ns']
    assert row['arrival'] <= row['sent'] <= times[0] <= row['first'] <= row['done']
    assert times == sorted(times) and len(times) == 128 and times[-1] <= row['done']
    ttft = row['first'] - row['arrival']
    total = times[-1] - times[0]
    gap = max(b-a for a, b in zip(times, times[1:]))
    valid = row['match']
    basic = valid and ttft <= LIMITS_MS['ttft']*10**6 and total <= (len(times)-1)*LIMITS_MS['tpot']*10**6
    return dict(valid=valid, basic=basic, strict=basic and gap <= LIMITS_MS['max_itl']*10**6,
                ttft_ms=ttft/1e6, tpot_ms=total/(len(times)-1)/1e6, max_itl_ms=gap/1e6)


def counts(rows):
    return dict(n=len(rows), failed=sum(bool(r.get('error')) for r in rows),
                mismatches=sum(r.get('match') is False for r in rows),
                **{k: sum(r[k] for r in rows) for k in ('valid', 'basic', 'strict')})


def analyze(rows):
    rows = [dict(r, **classify(r)) for r in rows]
    ok = [r for r in rows if not r.get('error')]
    checkpoints = {}
    for s in HORIZONS:
        t = s * SECOND
        arrived = [r for r in rows if r['arrival'] <= t]
        done = [r for r in arrived if r['done'] <= t]
        checkpoints[str(s)] = dict(arrived=len(arrived), pending=len(arrived)-len(done),
                                    queued=sum(r['sent'] > t for r in arrived), **counts(done))
    lo, hi = (s*SECOND for s in WINDOW)
    window = [r for r in rows if lo <= r['arrival'] < hi]
    seconds = (hi-lo)/SECOND
    active = sum(max(0, min(hi, r['done'])-max(lo, r['sent'])) for r in rows)
    output = sum(lo <= t < hi for r in ok for t in r['tokens_ns'])
    lengths = {str(n): counts([r for r in rows if r['input'] == n]) for n in sorted({r['input'] for r in rows})}
    return dict(total=counts(rows), inputs=lengths, checkpoints=checkpoints,
                errors=dict(Counter(r['error'] for r in rows if r.get('error'))),
                first_good=min((r['done']/SECOND for r in rows if r['basic']), default=None),
                last_done=max(r['done'] for r in rows)/SECOND,
                drain_s=max(0, max(r['done'] for r in rows)-hi)/SECOND,
                late=dict(**counts(window), basic_rps=sum(r['basic'] for r in window)/seconds,
                          strict_rps=sum(r['strict'] for r in window)/seconds,
                          output_tps=output/seconds, mean_inflight=active/(hi-lo),
                          by_input={n: counts([r for r in window if str(r['input']) == n]) for n in lengths}),
                points=[{k: r[k] for k in ('id','input','arrival','sent','done','valid','basic','strict',
                                          'ttft_ms','tpot_ms','max_itl_ms','error') if k in r} for r in rows])
