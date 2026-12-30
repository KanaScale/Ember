"""Recalculate the five service runs from request receipts and NVML samples, offline."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
from metrics import percentiles, request_metrics


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def writecsv(p, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@contextmanager
def compressed(path):
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as g,
        io.TextIOWrapper(g, encoding="ascii", newline="") as text,
    ):
        yield csv.writer(text, lineterminator="\n")


def peak(gpu, samples):
    return max(x["devices"][gpu]["used_bytes"] for x in samples) / 2**20


def counter(data, tag):
    vals = [v for k, _, v in data if k == "vllm:" + tag + "_total"]
    return int(sum(vals)) if vals else None


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("run", type=Path, help="c64 directory with A, B, V, S and C")
    arg.add_argument("--topic", type=Path, default=Path(__file__).resolve().parents[1])
    arg.add_argument("--ref", type=Path)
    arg.add_argument("--out", type=Path)
    opt = arg.parse_args()
    base, topic = opt.run, opt.topic
    dest = opt.out or topic / "data" / "c64"
    dest.mkdir(exist_ok=True, parents=True)
    cfg = read(topic / "config/serving.json")
    names = dict(zip(cfg["candidates"]["deployment_ids_2_5"], cfg["candidates"]["primary"]))
    refpath = opt.ref or base.parent.parent / "default-buckets-20261214/default/evidence/tokens.json"
    lookup = {e["prompt_sha256"]: e for e in read(refpath)}
    prompts = read(topic / cfg["synthetic"]["inputs"])
    with (topic / cfg["synthetic"]["manifest"]).open(encoding="utf8") as f:
        inputs = list(csv.DictReader(f))
    assert len(inputs) == len(prompts) == 133
    assert len({x["ids_sha256"] for x in inputs[5:]}) == 128
    for index, (p, m) in enumerate(zip(prompts, inputs)):
        assert hashlib.sha256(p.encode()).hexdigest() == m["text_sha256"] and int(m["index"]) == index
        assert int(m["output_tokens"]) == (32 if index < 5 else 1024)
        if index >= 5:
            assert int(m["input_tokens"]) == 2048
    lease = read(base / "release.json")["lease"]
    assert lease["state"] == "released" and lease["id"] == read(base / "claim.json")["id"]
    assert set(lease["gpu_ids"]) == set("4567")
    refs = [lookup[hashlib.sha256(t.encode()).hexdigest()] for t in prompts]
    requests, summary, devices, phases, warm, details = [], [], [], [], [], {}
    with compressed(dest / "tokens.csv.gz") as tokenlog, compressed(dest / "nvml.csv.gz") as samples:
        samples.writerow(["group", "sample_ns_from_batch", "phase", *[f"gpu_{k}_used_bytes" for k in "4567"]])
        tokenlog.writerow(["group", "request", "position", "token_id", "arrival_ns_from_batch"])
        for arm, engine_name in names.items():
            d = base / arm
            assert read(d / "prompts.json") == prompts
            assert (
                sha(d / "identity.before") == sha(d / "identity.after") == sha(base / "A/identity.before")
            ), arm
            allocation = read(d / "lease.json")
            assert any(
                x["id"] == lease["id"] and set(x["active_gpu_ids"]) == set("4567")
                for x in allocation["my_allocations"]
            )
            receipt = read(d / "summary.json")
            rows = read(d / "events.json")
            assert len(rows) == 133 and [x["index"] for x in rows] == list(range(133))
            lines = (d / "fincore").read_text(encoding="utf8").splitlines()
            assert len(lines) == 17
            resident = sum(int(s.split()[0]) >= int(s.split()[1]) for s in lines)
            batches = rows[5:]
            start = min(x["sent"] for x in batches)
            end = max(x["done"] for x in batches)
            assert max(x["done"] for x in rows[:5]) <= start
            ticks = np.sort(np.asarray([x["times"] for x in batches], dtype=np.int64).ravel())
            assert len(ticks) == 131072
            lo, hi = map(int, ticks[[32767, 98303]])
            count = 0
            for _, delta in sorted(
                [(x[k], sign) for x in batches for k, sign in [("sent", 1), ("done", -1)]]
            ):
                count += delta
                assert 0 <= count <= 64
            inflight = sum(max(0, min(x["done"], hi) - max(x["sent"], lo)) for x in batches) / (hi - lo)
            this = []
            for j, (r, ref) in enumerate(zip(rows, refs, strict=True)):
                nt = 32 if j < 5 else 1024
                t = r["times"]
                assert len(t) == len(r["token_ids"]) == len(ref["token_ids"]) == nt
                assert r["sent"] <= t[0] <= t[-1] <= r["done"] and sorted(t) == t
                diff = [i + 1 for i, (a, b) in enumerate(zip(r["token_ids"], ref["token_ids"])) if a != b]
                matches = hashlib.sha256(r["text"].encode()).hexdigest() == ref["text_sha256"]
                if j < 5:
                    warm.append(
                        {
                            "group": arm,
                            "index": j,
                            "output_tokens": nt,
                            "token_diffs": len(diff),
                            "positions": " ".join(map(str, diff)),
                            "text_ok": int(matches),
                        }
                    )
                    continue
                tokenlog.writerows(
                    (arm, j - 4, i, v, q - start) for i, (v, q) in enumerate(zip(r["token_ids"], t), 1)
                )
                measures = request_metrics(r["sent"], t[0], t[-1], r["done"], nt)
                measures.pop("driver_wait_ms")
                this.append(
                    dict(
                        group=arm,
                        request=j - 4,
                        prompt_index=j,
                        input_tokens=2048,
                        output_tokens=nt,
                        sent_ns=r["sent"] - start,
                        first_ns=t[0] - start,
                        last_ns=t[-1] - start,
                        done_ns=r["done"] - start,
                        **measures,
                        token_diffs=len(diff),
                        text_ok=int(matches),
                        distinct_timestamps=len(set(t)),
                    )
                )
            requests.extend(this)
            mem = [json.loads(s) for s in (d / "memory.jsonl").read_bytes().splitlines()]
            assert mem[0]["perf_ns"] <= rows[0]["sent"] and end < mem[-1]["perf_ns"]
            active = [x for x in mem if rows[0]["sent"] <= x["perf_ns"] <= end]
            maxgap = max(b["perf_ns"] - a["perf_ns"] for a, b in pairwise(active)) / 1e6
            warm_end = max(x["done"] for x in rows[:5])
            for x in mem:
                ts = x["perf_ns"]
                if ts < rows[0]["sent"]:
                    phase = "startup"
                elif ts <= warm_end:
                    phase = "warmup"
                elif ts < start:
                    phase = "gap"
                else:
                    phase = "measure" if ts <= end else "exit"
                samples.writerow([arm, ts - start, phase, *[x["devices"][k]["used_bytes"] for k in "4567"]])
            for gpu in "4567":
                devices.append(
                    {
                        "group": arm,
                        "gpu": gpu,
                        "request_peak_mib": peak(gpu, active),
                        "long_peak_mib": peak(gpu, (x for x in active if x["perf_ns"] >= start)),
                        "process_peak_mib": peak(gpu, mem),
                        "request_samples": len(active),
                        "max_sample_gap_ms": maxgap,
                    }
                )
            high = max(x["request_peak_mib"] for x in devices[-4:])
            assert high <= 32768 and high == receipt["peak"]
            for k in range(8):
                left = start if k == 0 else int(ticks[16384 * k - 1])
                right = int(ticks[16384 * (k + 1) - 1])
                phases.append(
                    {
                        "group": arm,
                        "segment": k + 1,
                        "count": 16384,
                        "start_ns": left - start,
                        "end_ns": right - start,
                        "tps": 16384e9 / (right - left),
                        "first_tokens": sum(left < r["times"][0] <= right for r in batches),
                        "last_tokens": sum(left < r["times"][-1] <= right for r in batches),
                    }
                )
            extra = {
                "sha256": {p.name: sha(p) for p in sorted(d.iterdir()) if p.is_file()},
                "config": read(d / "spec.json"),
                "command": read(d / "command.json"),
                "resident_shards": resident,
                "lease_observed": read(d / "lease.json")["now"],
                "id_sha256": hashlib.sha256(
                    np.array([r["token_ids"] for r in batches], dtype="<u4").tobytes()
                ).hexdigest(),
            }
            preempt = hits = None
            if arm in "AB":
                e = read(d / "engine.json")
                preempt, hits = e["kv_preemptions"], e["prefix_hit_tokens"]
                extra.update(deployment=read(d / "config.json"), ranks=[], schedule=e["graph_schedule"])
                for st, fin in zip(e["rank_startup"], e["rank_final"], strict=True):
                    s = st["stages"]
                    rec = {
                        "rank": st["rank"],
                        "captured": fin["cuda_capture_calls"],
                        "weights": s["execution_image"]["weights"],
                        "chunks": s["weight_pipeline"]["chunks"],
                        "prefill_source": s["prefill_plan_source"],
                        "prefill_plans": s["prefill_plan_calls"],
                        "prefill_forwards": s["prefill_warmup_forward_calls"],
                        "decode_forwards": st["graph_materialize"]["warmup_forward_calls"],
                    }
                    assert list(rec.values())[1:] == [0, 515, 245, "archive", 22, 0, 0]
                    extra["ranks"].append(rec)
                assert len(extra["ranks"]) == 4
                extra["memory_budget"] = e["memory_budget"]
                block = st["kv_capacity"]["bytes_per_block"]
                capacity = e["memory_budget"]["kv_budget_bytes"] // block * cfg["engine"]["page_tokens"]
                extra["optimizations"] = s["optimizations"]
                extra["startup_plan"] = s["startup_plan"]
            elif arm == "V":
                data = read(d / "metrics.json")
                extra["actual"] = read(d / "actual.json")
                capacity = int(re.search(r"kv_cache_size_tokens=(\d+)", extra["actual"]["cache_config"])[1])

                preempt, hits = counter(data, "num_preemptions"), counter(data, "prefix_cache_hits")
            else:
                log = (d / "server.log").read_text(encoding="utf8", errors="replace")
                capacity = int(re.search(r"max_total_num_tokens=(\d+)", log)[1])
                pairs = re.findall(r"Decode batch, #running-req: (\d+),.*?#queue-req: (\d+)", log)
                extra["decode_running_queue_pairs"] = sorted({(int(a), int(b)) for a, b in pairs})
                extra["restore_ranks"] = sorted(
                    set(
                        re.findall(
                            r"TP(\d+).*?init summary: cuda-graph persistence load, 7 graphs restored", log
                        )
                    )
                )
                if arm == "C":
                    assert len(extra["restore_ranks"]) == 4
                extra["retraction_messages"] = [
                    s[:300]
                    for s in log.splitlines()
                    if re.search("retract|preempt", s, re.IGNORECASE) and "server_args=" not in s
                ][:10]
            details[arm] = extra
            # Stream overlap is observable across engines, unlike their internal scheduling counters.
            changes = sorted((r["times"][k], sign) for r in batches for k, sign in ((0, 1), (-1, -1)))
            overlap = int(np.cumsum([v for _, v in changes]).max())
            valid = sum(x["token_diffs"] == 0 and x["text_ok"] == 1 for x in this)
            assert valid == 128
            a = {
                "group": arm,
                "engine": engine_name,
                "requests": len(this),
                "input_tokens": 128 * 2048,
                "output_tokens": len(ticks),
                "batch_s": (end - start) / 1e9,
                "batch_tps": len(ticks) * 1e9 / (end - start),
                "steady_s": (hi - lo) / 1e9,
                "steady_tps": 65536e9 / (hi - lo),
                "requests_per_s": 128e9 / (end - start),
                "all_tokens_per_s": 393216e9 / (end - start),
                "inflight": inflight,
                "peak_mib": high,
                "kv_tokens": capacity,
                "peak_streams": overlap,
                "n_ok": valid,
                "n_fail": len(this) - valid,
                "n_rejected": 0,
                "after_steady_s": (end - hi) / 1e9,
                "preemptions": preempt,
                "prefix_hits_tokens": hits,
                "steady_begin_ns": lo - start,
                "steady_end_ns": hi - start,
                "token_diffs": sum(x["token_diffs"] for x in this),
                "text_matches": sum(x["text_ok"] for x in this),
                "min_distinct_times": min(x["distinct_timestamps"] for x in this),
            }
            for k in ("ttft_ms", "tpot_ms", "latency_ms"):
                for pct, q in zip((50, 95, 99), percentiles([x[k] for x in this])):
                    a[f"{k}_p{pct}"] = float(q)
            for k in ("steady_tps", "batch_tps", "inflight"):
                assert abs(a[k] - receipt[k]) < 1e-8
            print(
                arm,
                round(a["steady_tps"], 2),
                round(a["batch_tps"], 2),
                a["peak_mib"],
                a["token_diffs"],
                a["text_matches"],
                resident,
            )
            summary.append(a)
    for k, items in [
        ("summary", summary),
        ("requests", requests),
        ("memory", devices),
        ("warmup", warm),
        ("segments", phases),
    ]:
        writecsv(dest / (k + ".csv"), items)
    (dest / "evidence.json").write_text(
        json.dumps(
            {
                "reference_sha256": sha(refpath),
                "driver_sha256": sha(base / "run.py"),
                "allocation": {k: lease[k] for k in ("id", "start", "end", "gpu_ids", "state")},
                "server_commit": (base / "A/identity.before").read_text(encoding="utf8").splitlines()[0],
                "groups": details,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
