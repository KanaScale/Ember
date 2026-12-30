"""Validate each offline replay, then derive the same-host timing and error reports."""

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timedelta
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from metrics import CFG, completion_times, percentiles, request_metrics
from model_default import ROOT, check_context


def read(p):
    return json.loads(p.read_bytes())


def table(path, data):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def completion_table(requests, engines):
    """One row per completion count. Each column is ordered independently."""
    times = {name: [] for name in engines.values()}
    for row in requests:
        times[engines[row["group"]]].append(int(row["done_ns"]))
    columns = [sorted(t) for t in times.values()]
    return [
        {"n": n, **{name: t / 1e9 for name, t in zip(times, ticks, strict=True)}}
        for n, ticks in enumerate(zip(*columns, strict=True), 1)
    ]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def memory(d, begin, ready, sent, done, gpus):
    peak = np.zeros((3, 4))
    gap = count = 0
    prev = None
    with (d / "memory.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            t = row["perf_ns"]
            if not begin <= t <= done:
                continue
            phase = 0 if t < ready else 1 if t < sent else 2
            mem = [row["devices"][gpu]["used_bytes"] / 2**20 for gpu in gpus]
            peak[phase] = np.maximum(peak[phase], mem)
            if phase == 2:
                count += 1
                gap = max(gap, t - (prev or sent))
                prev = t
    assert prev is not None
    return peak, count, max(gap, done - prev) / 1e6


def details(d, g):
    if g in "AB":
        e = read(d / "engine.json")
        ranks = []
        for st, fin in zip(e["rank_startup"], e["rank_final"], strict=True):
            stages = st["stages"]
            ranks.append(
                [
                    st["rank"],
                    fin["cuda_capture_calls"],
                    stages["execution_image"]["weights"],
                    stages["weight_pipeline"]["chunks"],
                    stages["prefill_plan_source"],
                    stages["prefill_plan_calls"],
                    stages["prefill_warmup_forward_calls"],
                    st["graph_materialize"]["warmup_forward_calls"],
                ]
            )
        assert len(ranks) == 4 and all(r[1:] == [0, 515, 245, "archive", 22, 0, 0] for r in ranks)
        return {
            "ranks": ranks,
            "attention": e["attention_profile"],
            "policy": e["scheduling_policy"],
            "kv_tokens": e["memory_budget"]["kv_budget_bytes"] // st["kv_capacity"]["bytes_per_block"] * 16,
            "preemptions": e["kv_preemptions"],
            "hits": e["prefix_hit_tokens"],
            "optimizations": stages["optimizations"],
            "plan": stages["startup_plan"],
        }
    if g == "V":
        m = read(d / "metrics.json")

        def counter(name):
            values = [v for k, _, v in m if k == "vllm:" + name + "_total"]
            return int(sum(values)) if values else None

        actual = read(d / "actual.json")
        match = re.search(r"kv_cache_size_tokens=(\d+)", actual["cache_config"])
        return {
            "kv_tokens": int(match[1]) if match else None,
            "preemptions": counter("num_preemptions"),
            "hits": counter("prefix_cache_hits"),
            "actual": actual,
        }
    log = (d / "server.log").read_text(errors="replace")
    found = sorted(
        set(re.findall(r"TP(\d+).*?init summary: cuda-graph persistence load, 7 graphs restored", log))
    )
    if g == "C":
        assert len(found) == 4
    cap = re.search(r"max_total_num_tokens=(\d+)", log)
    return {
        "kv_tokens": int(cap[1]) if cap else None,
        "restore_ranks": found,
        "retract_lines": sum(
            bool(re.search("retract|preempt", s, re.IGNORECASE)) and "server_args=" not in s
            for s in log.splitlines()
        ),
    }


def collect(base, dest, cells, trace="azure"):
    dest.mkdir(exist_ok=True, parents=True)
    manifest = ROOT / CFG["offline"]["directory"] / f"{trace}.csv"
    with manifest.open() as stream:
        jobs = list(csv.DictReader(stream))
    n = len(jobs)
    assert n == CFG["offline"]["sample_sizes"][trace]
    # Match the control selected by offline_worker, including its output budget.
    longest_job = max(jobs, key=lambda r: int(r["input_tokens"]) + int(r["output_tokens"]))
    full = not cells or trace != "azure"
    engines = dict(zip(CFG["candidates"]["deployment_ids_2_5"], CFG["candidates"]["primary"], strict=True))
    summary, events, curve, mem, checks, breakdown = [], [], [], [], [], []
    evidence = {}
    refs = {}
    first_ids = {}
    # A published cohort can span multiple replay directories and run suffixes.
    sources = {} if cells else read(base)
    if sources:
        assert sources.keys() == engines.keys()
        cells = list(engines)
    assert cells[0][0] == "A", "First group supplies the comparison IDs"
    for item in cells:
        g, tag = item[0], item[1:]
        origin = sources.get(g, {})
        d = Path(origin["path"]) if origin else base / (g + "-run" + tag)
        assert d.name.startswith(g + "-run")
        check = d.with_name(d.name.replace("-run", "-check", 1))
        cert = read(check / "validation.json")
        assert cert["passed"] and read(d / "validation.json")["passed"]
        clock = read(d / "clock.json")
        spec = read(d / "spec.json")
        assert spec.pop("manifest") == digest(manifest)
        assert spec.pop("jobs") == [
            [int(r["request"]), offset, int(r["input_tokens"]), int(r["output_tokens"])]
            for r, offset in zip(
                jobs, np.cumsum([0] + [int(r["input_tokens"]) for r in jobs[:-1]]), strict=True
            )
        ]
        assert sha_match(d) and sha_match(check)
        m = read(d / "marks.json")
        check_context(g, m["context"])
        start, ready, done = clock["start"], m["ready"], m["end"]
        rows = sorted(read(d / "events.json"), key=lambda r: r["request"])
        opening = min(r["sent"] for r in rows)
        assert len(rows) == n and start <= ready <= opening and max(r["done"] for r in rows) == done
        assert all(a["sent"] <= b["sent"] for a, b in pairwise(rows))
        state = 0
        for t, count in sorted((r[key], v) for r in rows for key, v in (("sent", 1), ("done", -1))):
            state += count
            assert 0 <= state <= 64
        assert state == 0
        actual = read(d / "command.json")
        control = read(check / "command.json")
        gpus = actual["env"]["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(gpus) == len(set(gpus)) == 4
        assert set(gpus) == set(cert["peak"]) == set(read(d / "validation.json")["peak"])
        assert control["env"]["CUDA_VISIBLE_DEVICES"].split(",") == gpus
        cpus = "90-179" if set(gpus) == {"4", "5", "6", "7"} else "0-89"
        assert actual["argv"][2] == control["argv"][2] == cpus
        peak, samples, gap = memory(d, start, ready, opening, done, gpus)
        assert peak[2].max() <= 32768
        for i, gpu in enumerate(gpus):
            mem.append(
                {
                    "group": g,
                    "rank" if full else "gpu": i if full else int(gpu),
                    "startup_mib": peak[0, i],
                    "request_mib": peak[2, i],
                    "samples": samples,
                    "max_gap_ms": gap,
                }
            )
        checked = read(check / "events.json")
        long = next(r for r in checked if r["request"] == -1)
        assert len(long["ids"]) == int(longest_job["output_tokens"])
        guard = details(check, g)
        checks.append(
            {
                "group": g,
                "ready_s": cert["ready_s"],
                "long_input": int(longest_job["input_tokens"]),
                "long_outputs": len(long["ids"]),
                "long_sha256": hashlib.sha256(np.array(long["ids"], dtype="<u4").tobytes()).hexdigest(),
                "test_same": cert["same"],
                "steady_output_tps": cert["steady_tps"],
                "peak_mib": max(cert["peak"].values()),
                "preemptions": guard.get("preemptions"),
                "save_load_match": cert.get("save_load_match"),
            }
        )
        stats = details(d, g)
        receipt = read(d / "lease.json")
        left = datetime.fromisoformat(receipt["now"])
        right = left + timedelta(seconds=(done - start) / 1e9)
        leases = []
        through = left
        for lease in sorted(receipt["my_allocations"], key=lambda l: l["start"]):
            end = datetime.fromisoformat(lease["end"])
            if (
                lease["state"] == "active"
                and lease["uid"] == receipt["uid"]
                and set(gpus) <= set(lease["active_gpu_ids"])
                and datetime.fromisoformat(lease["start"]) <= through < end
            ):
                leases.append(lease["id"])
                through = end
                if through >= right:
                    break
        assert through >= right
        evidence[g] = {
            "path": str(d),
            "manifest": digest(manifest),
            "spec": spec,
            "command": actual,
            "lease_ids": leases,
            "observed_at": receipt["now"],
            "runtime_context": m["context"],
            "preflight": cert,
            "check_events_sha256": digest(check / "events.json"),
            "load_identity": digest(d / "identity.before"),
            "save": read(d.parent / (g + "-save") / "validation.json") if g in "ABC" else None,
            "commit": (d / "identity.before").read_text().splitlines()[0],
            "resident": sum(
                int(l.split()[0]) >= int(l.split()[1]) for l in (d / "fincore").read_text().splitlines()
            ),
            "facts": stats,
            "sha256": {f.name: digest(f) for f in sorted(d.iterdir()) if f.is_file()},
        }
        if origin:
            for key in ("manifest", "command", "spec", "check_events_sha256", "load_identity", "save"):
                assert evidence[g][key] == origin[key], (g, key)
            for name, sha in origin["sha256"].items():
                assert evidence[g]["sha256"][name] == sha, (g, name)
            for key in ("source_sha256", "archive_sha256", "archive_settings", "versions",
                        "claim_end", "release_sha256"):
                if key in origin:
                    evidence[g][key] = origin[key]
            evidence[g]["validation"] = read(d / "validation.json")
            assert cert["same"] == 128 and evidence[g]["resident"] == 17
        if trace != "azure":
            evidence[g]["validation"] = read(d / "validation.json")
            assert cert["same"] == 128 and evidence[g]["resident"] == 17
            if g in "ABC":
                evidence[g]["archive_sha256"] = (d / "identity.before").read_text().splitlines()[-1].split()[0]
        first_ids[g] = [r["ids"][0] for r in rows]
        cohort = []
        for i, (r, j) in enumerate(zip(rows, jobs, strict=True), 1):
            assert r["request"] == int(j["request"]) == i
            x, y = int(j["input_tokens"]), int(j["output_tokens"])
            times, ids = r["times"], r["ids"]
            assert len(ids) == len(times) == y and min(ids) >= 0 and max(ids) < 151936
            assert all(a <= b for a, b in pairwise(times))
            args = request_metrics(r["sent"], times[0], times[-1], r["done"], y)
            if g == "A":
                refs[i] = ids
            cmp = refs.get(i)
            same_prefix = (
                next((k for k, (a, b) in enumerate(zip(ids, cmp)) if a != b), y) if cmp is not None else None
            )
            cohort.append(
                dict(
                    group=g,
                    request=i,
                    source_row=j["row"],
                    input_tokens=x,
                    output_tokens=y,
                    **args,
                    sent_ns=r["sent"] - start,
                    first_ns=times[0] - start,
                    last_ns=times[-1] - start,
                    done_ns=r["done"] - start,
                    distinct_times=len(set(times)),
                    prefix_vs_A=same_prefix,
                    output_sha256=hashlib.sha256(np.array(ids, dtype="<u4").tobytes()).hexdigest(),
                    text_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),
                )
            )
        events.extend(cohort)
        milestones = completion_times(
            [{"request": r["request"], "done_ns": r["done"], "ok": True} for r in rows], start, ready, n
        )
        assert milestones["complete"] and milestones["curve"][-1]["elapsed_s"] == (done - start) / 1e9
        sorted_rows = sorted(rows, key=lambda r: (r["done"], r["request"]))
        if full:
            third, second, last = sorted_rows[-3:]
            breakdown.append(dict(
                group=g, ready_s=(ready - start) / 1e9,
                **{f"ready_to_{n - 2}_s": (third["done"] - ready) / 1e9},
                last_two_s=(done - third["done"]) / 1e9,
                two_active_s=(second["done"] - third["done"]) / 1e9,
                one_active_s=(done - second["done"]) / 1e9,
                penultimate_id=second["request"], last_id=last["request"],
                total_s=(done - start) / 1e9,
            ))
        for entry in milestones["curve"]:
            entry["completed_outputs"] = sum(len(r["ids"]) for r in sorted_rows[: entry["n"]])
            curve.append(dict(group=g, **entry))
        nt = sum(len(r["ids"]) for r in rows)
        nx = sum(int(j["input_tokens"]) for j in jobs)
        assert nt == sum(int(j["output_tokens"]) for j in jobs)
        if trace == "toolagent":
            assert (nx, nt) == (14549860, 367212)
        elif trace == "azure":
            assert (nx, nt) == (11158167, 761500)
        s = {
            "group": g,
            "engine": engines[g],
            "requests": n,
            "input_tokens": nx,
            "output_tokens": nt,
            "ready_s": (ready - start) / 1e9,
            "first_token_s": (min(r["times"][0] for r in rows) - start) / 1e9,
            "first_response_s": (sorted_rows[0]["done"] - start) / 1e9,
            "processing_s": (done - ready) / 1e9,
            "total_s": (done - start) / 1e9,
            "throughput": nt * 1e9 / (done - start),
            "after_ready_tps": nt * 1e9 / (done - ready),
            "requests_s": n * 1e9 / (done - start),
            "all_tps": (nt + nx) * 1e9 / (done - start),
            "inflight": sum(r["done"] - r["sent"] for r in rows) / (done - opening),
            "peak_mib": peak[2].max(),
            "preemptions": stats.get("preemptions"),
            "hits": stats.get("hits"),
            "kv_tokens": stats["kv_tokens"],
            "single": sum(r["output_tokens"] == 1 for r in cohort),
            "exact_vs_A": sum(r["prefix_vs_A"] == r["output_tokens"] for r in cohort),
            "first_id_vs_A": sum(bool(r["prefix_vs_A"]) for r in cohort),
        }
        longest = cohort[int(longest_job["request"]) - 1]
        s["longest_match_check"] = int(longest["output_sha256"] == checks[-1]["long_sha256"])
        s["last_128_s"] = (done - sorted_rows[-129]["done"]) / 1e9
        s["last_request"] = sorted_rows[-1]["request"]
        for key in ["ttft_ms", "tpot_ms", "latency_ms"]:
            for q, v in zip((50, 95, 99), percentiles(r[key] for r in cohort), strict=True):
                s[f"{key}_p{q}"] = v
        summary.append(s)
        print(g, round(s["total_s"], 3), s["inflight"], s["peak_mib"], s["exact_vs_A"], s["first_id_vs_A"])
    by_group = {g: [r for r in events if r["group"] == g] for g in evidence}
    pairs = []
    for a, b in combinations(by_group, 2):
        pair = list(zip(by_group[a], by_group[b], strict=True))
        pairs.append(
            {
                "first": a,
                "second": b,
                "requests": n,
                "same_first": sum(x == y for x, y in zip(first_ids[a], first_ids[b], strict=True)),
                "exact_ids": sum(x["output_sha256"] == y["output_sha256"] for x, y in pair),
                "exact_text": sum(x["text_sha256"] == y["text_sha256"] for x, y in pair),
                "same_length": sum(x["output_tokens"] == y["output_tokens"] for x, y in pair),
            }
        )
    if pairs:
        table(dest / "agreement.csv", pairs)
    if breakdown:
        table(dest / "breakdown.csv", breakdown)
        table(dest / "completions.csv", completion_table(events, engines))
    for stem, rows in (
        ("summary", summary),
        ("requests", events),
        ("memory", mem),
        ("milestones", curve),
        ("controls", checks),
    ):
        table(dest / (stem + ".csv"), rows)
    (dest / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


def sha_match(d):
    return digest(d / "identity.before") == digest(d / "identity.after")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Replay directory with cells, or evidence.json for a fixed cohort")
    parser.add_argument("dest", type=Path)
    parser.add_argument("cells", nargs="*", help="Omit to validate and rebuild all five groups from evidence.json")
    parser.add_argument("--trace", choices=CFG["offline"]["sample_sizes"], default="azure")
    args = parser.parse_args()
    collect(args.base, args.dest, args.cells, args.trace)
