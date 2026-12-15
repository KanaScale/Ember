"""Rebuild the matched LOAD cost decomposition on h20 from the raw HTTP and worker traces."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from experiments.tp_turnover_report import client, read, sha, tokens

ROOT = Path("experiments/runs/mixed-cost-20261214")
OPS = ("gemm", "attention", "reduce")


def stage(r):
    if r["kind"] != "mixed":
        return r["kind"]
    if r["rows"] == 2048:
        return "full"
    return "short" if r["rows"] <= 128 else "other"


def bucket(pairs, detailed):
    rows, steps = zip(*pairs)
    out = dict(count=len(rows), seconds=sum(r["total"] for r in rows)/1000,
               mean_ms=mean(r["total"] for r in rows),
               decode_rows=Counter(q["decode"] for q in steps),
               backend=Counter(r.get("backend", "graph") for r in rows),
               prompt_tokens=sum(sum(q["chunks"]) for q in steps),
               first=sum(q["first"] for q in steps))
    if rows[0]["kind"] != "decode":
        out["stages_ms"] = {k:mean(r[k] for r in rows) for k in ("dispatch","front","body","tail")}
        out["host_body_issue_ms"] = mean(r["body_issue_us"] for r in rows)/1000
        if detailed:
            assert all(r["operator_calls"] == dict(gemm=256, attention=64, reduce=129) for r in rows)
            ops = {k:mean(r["operator_ms"][k] for r in rows) for k in OPS}
            ops["remaining"] = out["mean_ms"]-sum(ops.values())
            out["operators_ms"] = ops
    return out


def timeline(events, steps, a, b, detailed=False, steady=False):
    ids = [i for i,r in enumerate(events) if a <= r["begin_ns"] < b]
    groups = defaultdict(list)
    chunks = defaultdict(list)
    for i in ids:
        r,q = events[i],steps[i]
        groups[stage(r)].append((r,q))
        for n,t in zip(q["ids"], q["chunks"]):
            chunks[n].append(t)
    if steady:
        assert set(groups) == {"decode","full","short"}
        assert all(r["backend"] == "fa2" and not r["cap"] and len(q["chunks"]) == 1
                   for k in ("full","short") for r,q in groups[k])
        assert all(len(c)==2 for c in chunks.values())
    buckets = {k:bucket(pairs, detailed and steady) for k,pairs in groups.items()}
    shapes = defaultdict(list)
    if steady:
        for r,q in groups["short"]:
            shapes[r["rows"]].append((r,q))
    # Charge the gap after a command to its interval. Do not include inter-batch idle.
    gap = sum(events[i+1]["gap"] for i in ids if i+1 < len(events)
              and (steady or i != ids[-1]))/1000
    cpu = {k[:-3]+"_s":sum(steps[i][k] for i in ids)/1e9 for k in ("plan_ns","admit_ns","evict_ns")}
    cpu.update({k:sum(steps[i][k] for i in ids) for k in ("groups","dropped")})
    return dict(seconds=(b-a)/1e9, indices=[ids[0],ids[-1]], buckets=buckets, gap_s=gap,
                residual_s=(b-a)/1e9-gap-sum(v["seconds"] for v in buckets.values()),
                cpu=cpu, prompt_chunks=Counter("+".join(map(str,c)) for c in chunks.values()),
                short_by_rows={n:bucket(pairs,detailed) for n,pairs in shapes.items()})


def profile(path, reference, detailed):
    info = client(path)
    s = info["summary"]
    assert s["first_matches"] and s["four_matches"] == 4 and s["reference_matches"] == 128
    assert tokens(path) == reference
    m = read(path/"before.json")
    e = read(path/"evidence/final.json")["execution"]
    cfg = read(path/"config.json")
    assert e["memory_budget"]["kv_group_limit"] == 225 and not e["kv_preemptions"]
    assert e["lifetime_admission"] == cfg["lifetime_admission"] == cfg["guard_decode_cost"] == (path.name=="guarded")
    for r in e["rank_startup"]:
        assert not r["capture_calls"] and not r["cuda_capture_calls"]
        assert r["stages"]["live_kv_buckets"] and r["stages"]["optimizations"]["attention"]=="shared-compact-tc"
    raw = read(path/"steps.json")
    steps = [q for q in raw if q["chunks"] or q["decode"]]
    stream = read(path/"stream.json")
    start,end = min(q["sent"] for q in stream),max(q["done"] for q in stream)
    assert abs(s["batch_tps"]-s["tokens"]*1e9/(end-start))<1e-5
    a,b = s["steady_start_ns"],s["steady_end_ns"]
    ranks = []
    assert len(e["rank_final"]) == 4
    for i,r in enumerate(e["rank_final"]):
        events = read(path/f"rank-{i}.json")
        assert not r["eager_batch_sizes"] and not r["cuda_capture_calls"]
        assert len(events) == len(steps) == r["worker_preparation"]["commands"]
        assert all(t["rows"] == q["decode"]+sum(q["chunks"]) and t["total"]>0 and t["gap"]>=0
                   for t,q in zip(events,steps))
        assert sum(t["kind"]=="mixed" for t in events)==r["mixed_forward_batches"]
        ranks.append(dict(steady=timeline(events,steps,a,b,detailed,True),
                          batch=timeline(events,steps,start,end), replay=r["graph_replay_buckets"]))
        assert ranks[-1]["steady"]["buckets"]["short"]["first"] == info["steady"]["starts"]
        assert sum(ranks[-1]["batch"]["prompt_chunks"].values()) == len(stream)
    env = read(path/"command.json")["env"]
    del env["EMBER_MIXED_PROFILE"]
    files = ["steps.json","changes.patch","before.json","command.json","config.json",
             "summary.json","evidence/tokens.json","evidence/final.json",*(f"rank-{i}.json" for i in range(4))]
    return dict(**info, config=cfg, env=env, commit=m["commit"], archive=m["archive"]["complete.json"],
                allocation_utc=read(path/"allocation.json")["now"], matched_requests=len(reference),
                sources={k:v for k,v in m["sha256"].items() if "/mixed-cost-20261214/" not in k},
                hashes={k:sha(path/k) for k in files}, ranks=ranks, lifetime=e["lifetime_admissions"],
                preemptions=e["kv_preemptions"], empty_plans=len(raw)-len(steps),
                before_s=(a-start)/1e9, after_s=(end-b)/1e9)


def delta(x,y):
    # Price count changes at static mean cost, then reprice all guarded steps.
    out = {}
    for k in x["buckets"].keys() | y["buckets"].keys():
        u,v = x["buckets"].get(k,{}),y["buckets"].get(k,{})
        price = u.get("mean_ms", v.get("mean_ms"))
        volume = (v.get("count",0)-u.get("count",0))*price/1000
        cost = v.get("count",0)*(v.get("mean_ms",price)-price)/1000
        out[k] = dict(count_s=volume, unit_s=cost, total_s=volume+cost)
    total = y["seconds"]-x["seconds"]
    gaps = y["gap_s"]-x["gap_s"]
    residual = y["residual_s"]-x["residual_s"]
    assert abs(total-gaps-residual-sum(v["total_s"] for v in out.values()))<1e-7
    return dict(seconds=total, stages=out, gap_s=gaps, residual_s=residual)


def main():
    reference = tokens(ROOT.parent/"capabilities-20261213/tp-verified")
    report = {}
    for mode,path in (("light",ROOT/"light"),("detail",ROOT)):
        x,y = [profile(path/arm, reference, mode=="detail") for arm in ("static","guarded")]
        for k in ("commit","archive","sources","env"):
            assert x[k]==y[k],k
        assert x["hashes"]["changes.patch"]==y["hashes"]["changes.patch"]
        assert dict(x["config"],lifetime_admission=True,guard_decode_cost=True)==y["config"]
        diff = {w:[delta(i[w],j[w]) for i,j in zip(x["ranks"],y["ranks"])] for w in ("steady","batch")}
        report[mode] = dict(static=x,guarded=y,delta=diff)
        print(mode, diff["steady"][0])
    for name in ("static","guarded"):
        x,y = report["light"][name],report["detail"][name]
        assert x["config"]==y["config"] and x["archive"]==y["archive"]
        assert dict(x["env"],EMBER_TURNOVER_EVENTS="device")==y["env"]
        def shared_sources(run):
            return {k:v for k,v in run["sources"].items() if not k.endswith("/mixed_cost.py")}
        assert shared_sources(x)==shared_sources(y)
    dst = Path("experiments/results")/ROOT.name
    dst.mkdir(exist_ok=True)
    target = dst/"analysis.json"
    target.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(target, sha(target))


if __name__ == "__main__":
    main()
