"""Recompute P0-2 and TP4 turnover metrics from the h20 raw traces."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(path):
    rows = read(path/'evidence/tokens.json')
    assert len(rows) == 133
    # Requests may finish out of order.
    return sorted((r['prompt_sha256'], r['token_ids']) for r in rows)


def segment(ts, events, lo, hi):
    start, end = events[lo-1], events[hi-1]
    emitting = sum(max(0, min(end, t[-1])-max(start, t[0])) for t in ts)
    return dict(first=lo, last=hi, seconds=(end-start)/1e9,
                emitting=emitting/(end-start), tps=(hi-lo)*1e9/(end-start),
                starts=sum(start < t[0] <= end for t in ts),
                finishes=sum(start < t[-1] <= end for t in ts))


def client(path):
    r = read(path/'summary.json')
    rows = read(path/'stream.json')
    assert r['identical'] and len(rows) == 128 and not read(path/'cleanup.json')['remaining']
    assert read(path/'before.json') == read(path/'after.json')
    assert all([n for t, n in row['counts']] == list(range(1, 1025)) for row in rows)
    ts = [[t for t, n in row['counts']] for row in rows]
    events = sorted(t for request in ts for t in request)
    start, end = events[32767], events[98303]
    assert (start, end) == (r['steady_start_ns'], r['steady_end_ns'])
    cuts = [32768, 49152, 73728, 98304]
    full = segment(ts, events, cuts[0], cuts[-1])
    pieces = [segment(ts, events, x, y) for x, y in zip(cuts, cuts[1:])]
    assert abs(full['tps']-r['steady_tps']) < 1e-6
    firsts = sorted(t[0] for t in ts if start < t[0] <= end)
    gaps = sorted(y-x for t in ts for x,y in zip(t,t[1:]))
    return dict(itl_p99_ms=gaps[int(len(gaps)*0.99)]/1e6, itl_max_ms=gaps[-1]/1e6,
                summary=r, stream_sha256=sha(path/'stream.json'), steady=full, parts=pieces,
                max_first_token_gap_s=max(y-x for x, y in zip(firsts, firsts[1:]))/1e9)


def schedule(path, start, end):
    steps = read(path/'steps.json')
    final = read(path/'evidence/final.json')['execution']
    ranks = final['rank_final']
    issued = sum(bool(x['decode'] or x['chunks']) for x in steps)
    assert len(ranks) == 4 and all(
        issued == r['worker_preparation']['commands'] and r['cuda_capture_calls'] == 0
        and sum(sum(x['chunks']) for x in steps) == r['prefill_tokens']
        and sum(x['decode'] for x in steps if x['chunks']) == r['mixed_forward_decode_rows']
        and r['mixed_shapes'] == ranks[0]['mixed_shapes'] for r in ranks)
    ss = [x for x in steps if start <= x['start'] < end]
    mixed = [x for x in ss if x['chunks']]
    chunks = Counter(n for x in mixed for n in x['chunks'])
    pressure = [x for x in mixed if x['decode'] == 16 and x['chunks'] == [16]*48]
    shapes = ranks[0]['mixed_shapes']
    def full_mixed(x):
        return x['decode'] >= 50 and x['decode'] + sum(x['chunks']) == 2048

    intervals = [(y['start']-x['start'])/1e6 for w, x, y in zip(ss, ss[1:], ss[2:])
                 if full_mixed(w) and full_mixed(x) and full_mixed(y)]
    from statistics import median
    return dict(peak_plan_ms=max(x['plan_ns'] for x in steps)/1e6,
                full_steps=len(intervals), full_interval_ms=median(intervals) if intervals else None,
                groups=final['memory_budget']['kv_group_limit'], preemptions=final['kv_preemptions'],
                captures=[r['cuda_capture_calls'] for r in ranks], policy=final['graph_schedule'],
                commands=issued, empty=len(steps)-issued, plan_s=sum(x['plan_ns'] for x in ss)/1e9,
                mixed_plan_s=sum(x['plan_ns'] for x in mixed)/1e9,
                mixed_steps=len(mixed), prefill_tokens=sum(n*v for n, v in chunks.items()),
                chunks=sum(chunks.values()), chunks16=chunks[16], shape784=len(pressure),
                shape784_no_free=sum(not x['free'] and not x['left'] for x in pressure),
                evictions=sum(x['dropped'] for x in mixed), mixed_all=ranks[0]['mixed_forward_batches'],
                full_fa3=sum(v[0] for k, v in shapes.items() if k.endswith(':fa3')),
                prefill_replays=ranks[0]['prefill_graphs']['replays'])


def gpu(path, summary):
    details = []
    for rank in range(4):
        rows = read(path/f'rank-{rank}.json')
        start, end = summary['steady_start_ns'], summary['steady_end_ns']
        ss = [x for x in rows if start <= x['begin_ns'] < end]
        mixed = [x for x in ss if x['kind'] == 'mixed']
        assert all(x['operator_calls'] == dict(reduce=129, gemm=256, attention=64) for x in mixed)

        def times(steps):
            return dict(count=len(steps), rows=sum(x['rows'] for x in steps),
                        decode=sum(x.get('decode', 0) for x in steps),
                        total_ms=sum(x['total'] for x in steps), gap_ms=sum(x['gap'] for x in steps),
                        **{name+'_ms': sum(x['operator_ms'].get(name, 0) for x in steps)
                           for name in ('gemm', 'attention', 'reduce')})

        initial = [x for x in rows if x['kind'] == 'mixed' and x['begin_ns'] < start]
        details.append(dict(rank=rank, mixed=times(mixed),
                            decode=times([x for x in ss if x['kind'] == 'decode']),
                            fa2=times([x for x in mixed if x['backend']=='fa2']),
                            fa3=times([x for x in mixed if x['backend']=='fa3']),
                            early=times([x for x in initial if x['rows']==2048 and x['decode']<10]),
                            turnover=times([x for x in mixed if x['rows']==2048 and x['decode']>=50])))
    return details


def main(folder):
    source = folder.parent/'p02-20261212'
    report = {name:client(source/name) for name in ('hot-f','hot-a2','hot-v2','hot-c2')}
    ref = tokens(source/'hot-f')
    assert sum(len(ids) for _, ids in ref) == 131232
    old = read(source/'hot-f/before.json')
    for arm in ('base','pack','leaf','device','short','pack-short','pack-short-leaf'):
        path = folder/arm
        entry = report[arm] = client(path)
        before = read(path/'before.json')
        r = entry['summary']
        assert tokens(path) == ref
        assert r['first_matches'] and r['reference_matches']==128 and r['four_matches']==4
        assert r['request_mib'] <= 32768 and before['archive']==old['archive']
        assert before['commit']==old['commit']
        assert read(path/'config.json')==read(source/'hot-f/config.json')
        runtime_changes = [f for f, h in old['sha256'].items() if before['sha256'][f]!=h]
        assert all(f.endswith('/experiments/external_startup.py') for f in runtime_changes)
        entry['schedule'] = schedule(path, r['steady_start_ns'], r['steady_end_ns'])
        steps = read(path/'steps.json')
        streams = read(path/'stream.json')
        _, left, right = max((b-a, a, b) for row in streams
                             for (a,_), (b,_) in zip(row['counts'], row['counts'][1:]))
        entry['longest_itl_plans'] = [x for x in steps if x['start'] < right
                                      and x['start']+x['plan_ns'] > left]
        entry['output_ids_match'] = len(ref)
        entry['release'] = read(folder/f'{arm}.release')['lease']
        assert entry['release']['state']=='released'
        entry['evidence'] = {k:sha(path/k) for k in ('before.json', 'command.json', 'steps.json',
                                                     'changes.patch','evidence/tokens.json')}
        entry['probe_sources'] = {k:h for k,h in before['sha256'].items()
                                  if k.endswith(('tp_turnover.py','mixed_profile.py','external_startup.py'))}
        if arm=='device':
            entry['gpu'] = gpu(path, r)
    return report


if __name__ == '__main__':
    result = main(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2)+'\n')
