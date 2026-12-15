"""Audit one KV budget sweep and compare HTTP windows with identical input and output work."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from experiments.matched_work import candidates, describe, bounds, OUTPUT, CENTER, TURNOVER
from experiments.tp_turnover_report import client, read, sha, tokens

ROOT = Path("experiments/runs/kv-ceiling-20261214")
GROUPS = (225,235,253,289)


def audit(d,reference):
    info = client(d)
    s = info["summary"]
    assert tokens(d)==reference and s["reference_matches"]==128 and s["min_updates"]==1024
    assert s["first_matches"] and s["four_matches"]==4 and s["stagger_ms"]==400
    cfg = read(d/"config.json")
    e = read(d/"evidence/final.json")["execution"]
    mem = e["memory_budget"]
    groups = int(d.name)
    assert mem["kv_group_limit"]==groups and mem["kv_budget_bytes"]==groups*32*2**20
    assert not e["kv_preemptions"] and not e["lifetime_admission"] and not e["lifetime_admissions"]
    before = read(d/"before.json")
    assert before["archive"]["complete.json"]==sha(ROOT/"archive/complete.json")
    rows = read(d/"rank-0.json")
    plans = [q for q in read(d/"steps.json") if q["decode"] or q["chunks"]]
    replay = e["rank_final"][0]["graph_replay_buckets"]
    hist = Counter(r["rows"] for r in rows if r["kind"]=="decode")
    width = max(hist,key=hist.get)
    buckets = cfg["decode_buckets"]
    bucket = next(b for b in buckets if b>=width)
    expected = Counter(str(next(b for b in buckets if b>=r["rows"])) for r in rows if r["kind"]=="decode")
    assert expected==replay and width==groups//6
    assert len(e["rank_startup"])==len(e["rank_final"])==4
    for i,(a,b) in enumerate(zip(e["rank_startup"],e["rank_final"])):
        assert a["stages"]["live_kv_buckets"] and not a["capture_calls"] and not a["cuda_capture_calls"]
        assert b["graph_replay_buckets"]==replay and not b["eager_batch_sizes"] and not b["cuda_capture_calls"]
        trace = read(d/f"rank-{i}.json")
        assert len(trace)==len(plans)==b["worker_preparation"]["commands"]
        assert all(t["rows"]==q["decode"]+sum(q["chunks"]) for t,q in zip(trace,plans))
    main = [r["total"] for r in rows if r["kind"]=="decode" and r["rows"]==width]
    cmd = read(d/"command.json")
    env = cmd["env"]
    del env["EMBER_MIXED_PROFILE"]
    assert env["EMBER_DECODE_LIVE_KV"]=="1" and cmd["cpu"]==list(range(90,180))
    files = ["steps.json","changes.patch","before.json","command.json","config.json","allocation.json",
             "summary.json","evidence/tokens.json","evidence/final.json",*(f"rank-{i}.json" for i in range(4))]
    info.update(hashes={k:sha(d/k) for k in files}, config=cfg, env=env,
                sources={k:v for k,v in before["sha256"].items() if "/kv-ceiling-20261214/" not in k},
                commit=before["commit"],archive=before["archive"]["complete.json"],
                allocation_utc=read(d/"allocation.json")["now"],memory=mem,matched_requests=len(reference),
                replay=replay,live=hist,main_width=width,main_bucket=bucket,main_ms=mean(main),
                preemptions=e["kv_preemptions"], extra_mib=(groups-GROUPS[0])*32,
                batch_seconds=s["tokens"]/s["batch_tps"],
                steady_prefill=sum(sum(q["chunks"]) for q,r in zip(plans,rows)
                                   if s["steady_start_ns"]<=r["begin_ns"]<s["steady_end_ns"]))
    pool,peak = candidates(d,info,reference)
    assert peak==width
    return info,pool


def nearest(rows):
    return min(rows,key=lambda row:(abs(row[0]-CENTER),row[0]))


def main():
    reference = tokens(ROOT.parent/"capabilities-20261213/tp-verified")
    save = ROOT/"save"
    assert read(save/"summary.json")["passed"] and not read(save/"cleanup.json")["remaining"]
    assert read(save/"before.json")==read(save/"after.json")
    runs,windows = {},{}
    for g in GROUPS:
        record,pool = audit(ROOT/str(g),reference)
        runs[g],windows[g] = record,pool
        base = runs[GROUPS[0]]
        for k in ("sources","env","commit","archive"):
            assert record[k]==base[k],k
        assert record["config"]==dict(base["config"],load_kv_groups=g)
        assert record["memory"]["rank_non_kv_bytes"]==base["memory"]["rank_non_kv_bytes"]
        assert record["hashes"]["changes.patch"]==base["hashes"]["changes.patch"]==sha(save/"changes.patch")
    # Rank common work by distance to 64 starts first, then by output position. Never rank by latency.
    common = set.intersection(*(set(pool) for pool in windows.values()))
    def distance(key):
        return (abs(key[0]-TURNOVER),sum(abs(nearest(p[key])[0]-CENTER) for p in windows.values()),key)
    chosen = min(common,key=distance)
    print("equal work",chosen,"shared",len(common))
    for g,record in runs.items():
        pool = windows[g]
        record["equal"] = describe(ROOT/str(g),nearest(pool[chosen]),chosen)
        x = record["equal"]
        assert x["output_end"]-x["output_start"]==OUTPUT
        check = min((k for k in pool if k[0]==TURNOVER),key=lambda k:(abs(nearest(pool[k])[0]-CENTER),k))
        off,a,b,prior = nearest(pool[check])
        record["turnover64"] = dict(prefill=check[1],offset=off,tps=OUTPUT*1e9/(b-a))
        if g!=GROUPS[0]:
            record["sensitivity"] = [dict(starts=n,prefill=p,**bounds(windows[GROUPS[0]][n,p],pool[n,p]))
                                      for n,p in sorted(common)]
        print(g,record["main_ms"],x["output_start"],x["tps"],record["turnover64"])
    out = dict(save=read(save/"cost.json"),save_before=sha(save/"before.json"),
               starts=chosen[0],prefill=chosen[1],output=OUTPUT,runs=runs)
    path = Path("experiments/results")/ROOT.name
    path.mkdir(exist_ok=True)
    target = path/"analysis.json"
    target.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(target,sha(target))


if __name__=="__main__":
    main()
