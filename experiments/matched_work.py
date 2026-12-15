"""Compare equal Prefill and output work in existing h20 traces, without retiming LOAD."""
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate, groupby
import json
from pathlib import Path

from experiments.mixed_cost_report import ROOT, timeline, delta
from experiments.tp_turnover_report import client, read, sha, tokens

RESULTS = Path("experiments/results")
OUTPUT = 65536
TURNOVER = OUTPUT // 1024
CENTER = OUTPUT // 2


def stream_times(path):
    requests = read(path/"stream.json")
    stamps = sorted(t for r in requests for t,_ in r["counts"])
    assert len(stamps) == 2*OUTPUT
    return (stamps, sorted(r["counts"][0][0] for r in requests),
            sorted(r["counts"][-1][0] for r in requests), min(r["sent"] for r in requests))


def intervals(times, peak):
    stamps, first, last, _ = times
    for offset in range(1, len(stamps)-OUTPUT+1):
        a,b = stamps[offset-1],stamps[offset+OUTPUT-1]
        starts = bisect_right(first,a)
        ends = bisect_right(last,a)
        if starts-ends != peak:
            continue
        n = bisect_right(first,b)-starts
        if n and n == bisect_right(last,b)-ends:
            yield offset,a,b,starts,n


def candidates(path, meta, reference):
    for f,digest in meta["hashes"].items():
        assert sha(path/f) == digest
    assert client(path)["stream_sha256"] == meta["stream_sha256"]
    assert tokens(path) == reference
    times = stream_times(path)
    rows = read(path/"rank-0.json")
    steps = [s for s in read(path/"steps.json") if s["decode"] or s["chunks"]]
    assert len(rows) == len(steps)
    begin = [r["begin_ns"] for r in rows]
    assert begin == sorted(begin)
    base = bisect_right(begin,times[3]-1)
    peak = max(s["decode"] for s in steps[base:])
    inputs = list(accumulate((sum(s["chunks"]) for s in steps),initial=0))
    first = list(accumulate((s["first"] for s in steps),initial=0))
    assert first[-1]-first[base] == 128
    assert sum(s["decode"] for s in steps[base:]) == 128*1023

    # Exclude ramp-up and drain. Keep the longest stretch at peak or one row below.
    def steady(i):
        return (steps[i]["decode"] >= peak-1 and
                (not steps[i]["chunks"] or rows[i]["rows"] == 2048 or rows[i]["rows"] <= 128))

    spans = [list(g) for ok,g in groupby(range(base,len(rows)),steady) if ok]
    span = max(spans,key=len)
    valid = defaultdict(list)
    for off,a,b,prior,n in intervals(times,peak):
        i,j = bisect_right(begin,a),bisect_right(begin,b)
        if not span[0] < i < j <= span[-1]:
            continue
        # Neither endpoint can split a prompt. Cross-check HTTP starts against issued steps.
        if any(rows[k]["kind"] != "decode" for k in (i-1,i,j-1,j)):
            continue
        if first[i]-first[base] != prior or first[j]-first[i] != n:
            continue
        valid[n,inputs[j]-inputs[i]].append((off,a,b,prior))
    return valid,peak


def bounds(left,right):
    def limits(rows):
        secs = [(b-a)/1e9 for off,a,b,prior in rows]
        return dict(offsets=len(rows), min_s=min(secs), max_s=max(secs))
    x,y = limits(left),limits(right)
    return dict(static=x,guarded=y,low_pct=100*(x["min_s"]/y["max_s"]-1),
                high_pct=100*(x["max_s"]/y["min_s"]-1))


def describe(path,window,key):
    off,a,b,prior = window
    steps = [s for s in read(path/"steps.json") if s["decode"] or s["chunks"]]
    ranks = []
    for rank in range(4):
        r = timeline(read(path/f"rank-{rank}.json"),steps,a,b,steady=True)
        stages = r["buckets"]
        assert stages["full"]["count"] == stages["short"]["count"] == key[0]
        assert sum(g["prompt_tokens"] for g in stages.values()) == key[1]
        ranks.append(r)
    return dict(output_start=off,output_end=off+OUTPUT,prior_starts=prior,
                seconds=(b-a)/1e9,tps=OUTPUT*1e9/(b-a),ranks=ranks)


def aligned_offsets(xs,ys):
    # Hold output position fixed and retain every equal-turnover pair.
    x,y = [{off:(n,p,b-a) for (n,p),rows in pool.items() for off,a,b,_ in rows}
           for pool in (xs,ys)]
    paired = defaultdict(list)
    for off in sorted(x.keys() & y.keys()):
        n,p,dx = x[off]
        m,q,dy = y[off]
        if n == m:
            paired[n,p,q].append((off,100*(dx/dy-1)))
    return [dict(starts=n,static_prefill=p,guarded_prefill=q,offsets=len(rows),
                 first_offset=rows[0][0],last_offset=rows[-1][0],
                 low_pct=min(v for _,v in rows),high_pct=max(v for _,v in rows))
            for (n,p,q),rows in paired.items()]


def service_check(meta,reference):
    # These earlier LOADs have client timestamps but no per-command Prefill trace.
    results = {}
    windows = []
    for name,sub in (("static","reverse/static"),("guarded","guarded")):
        path = ROOT.parent/"lifetime-service-20261214"/sub
        info = client(path)
        assert tokens(path) == reference and read(path/"config.json") == meta[name]["config"]
        peak = read(path/"buckets.json")["peak"]
        rows = [r[:4] for r in intervals(stream_times(path),peak) if r[4]==TURNOVER]
        windows.append(rows)
        off,a,b,prior = min(rows,key=lambda r:(abs(r[0]-CENTER),r[0]))
        results[name] = dict(path=str(path),stream_sha256=info["stream_sha256"],prior_starts=prior,
                             output_start=off,seconds=(b-a)/1e9,tps=OUTPUT*1e9/(b-a))
    results["bounds"] = bounds(*windows)
    results["throughput_pct"] = 100*(results["guarded"]["tps"]/results["static"]["tps"]-1)
    return results


def compare(paths,meta,reference):
    (xs,px),(ys,py) = [candidates(p,m,reference) for p,m in zip(paths,meta)]
    keys = sorted(xs.keys() & ys.keys())
    eligible = [k for k in keys if k[0]==TURNOVER]
    # Select by position only. Never use elapsed time or observed throughput to pick a pair.
    def nearest(rows):
        return min(rows,key=lambda r:(abs(r[0]-CENTER),r[0]))
    def distance(k):
        return sum(abs(nearest(v[k])[0]-CENTER) for v in (xs,ys))
    key = min(eligible,key=distance)
    x,y = [describe(p,nearest(v[key]),key) for p,v in zip(paths,(xs,ys))]
    sensitivity = [dict(starts=n,prefill=p,**bounds(xs[n,p],ys[n,p])) for n,p in keys]
    return dict(peak=[px,py],outputs=OUTPUT,prefill=key[1],starts_and_finishes=key[0],
                static=x,guarded=y,throughput_pct=100*(x["seconds"]/y["seconds"]-1),
                delta=[delta(i,j) for i,j in zip(x["ranks"],y["ranks"])],sensitivity=sensitivity,
                same_offset=aligned_offsets(xs,ys))


def main():
    src = RESULTS/ROOT.name/"analysis.json"
    summary = read(src)
    report = dict(source_sha256=sha(src))
    reference = tokens(ROOT.parent/"capabilities-20261213/tp-verified")
    for mode,root in (("light",ROOT/"light"),("detail",ROOT)):
        arms = ("static","guarded")
        r = compare([root/k for k in arms],[summary[mode][k] for k in arms],reference)
        report[mode] = r
        print(mode,r["prefill"],r["throughput_pct"],r["delta"][0])
        for name in arms:
            a = r[name]
            print(name,a["output_start"],a["prior_starts"],a["tps"],a["seconds"])
        sizes = r["sensitivity"]
        print("all",len(sizes),min(k["low_pct"] for k in sizes),max(k["high_pct"] for k in sizes))
        print([k for k in sizes if k["starts"]==TURNOVER])
    report["service_turnover_only"] = service_check(summary["light"],reference)
    target = src.with_name("matched-work.json")
    target.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(target,sha(target))


if __name__ == "__main__":
    main()
