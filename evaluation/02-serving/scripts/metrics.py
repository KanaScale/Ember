"""Request metrics in ms. C64 smoke check reads a historical h20 load/events.json."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from datasets import CONFIG_PATH, ROOT

CFG = json.loads(CONFIG_PATH.read_bytes())


def request_metrics(sent_ns, first_ns, last_ns, done_ns, n_output, scheduled_ns=None):
    start = sent_ns if scheduled_ns is None else scheduled_ns
    if not (start <= sent_ns <= first_ns <= last_ns <= done_ns and n_output > 0):
        raise ValueError("Bad request timeline")
    return dict(ttft_ms=(first_ns-start)/1e6,
                tpot_ms=(last_ns-first_ns)/(n_output-1)/1e6 if n_output > 1 else None,
                latency_ms=(done_ns-start)/1e6, driver_wait_ms=(sent_ns-start)/1e6)


def percentiles(values):
    a = [x for x in values if x is not None]
    if not a:
        return [None] * 3
    return np.percentile(a, CFG["metrics"]["percentiles"], method="linear").tolist()


def completion_times(rows, process_ns, ready_ns, expected, milestones=None):
    """Cumulative full replies in one continuous run. Request IDs are one-based."""
    if not 0 <= process_ns <= ready_ns or expected <= 0:
        raise ValueError("Bad process timeline or sample size")
    seen, done = set(), []
    for row in rows:
        request = row["request"]
        if not isinstance(row["ok"], bool) or not 1 <= request <= expected or request in seen or row["done_ns"] < ready_ns:
            raise ValueError(f"Invalid completion for request {request}")
        seen.add(request)
        if row["ok"]:
            done.append((row["done_ns"], request))
    done.sort()
    points = CFG["offline"]["milestones"] if milestones is None else milestones
    curve = []
    for n in sorted({expected, *points}):
        if not 1 <= n <= expected:
            continue
        t, request = done[n-1] if n <= len(done) else (None, None)
        curve.append({
            "n": n, "request": request,
            "elapsed_s": (t-process_ns)/1e9 if t is not None else None,
            "from_ready_s": (t-ready_ns)/1e9 if t is not None else None,
        })
    return {
        "complete": len(done) == expected, "expected": expected, "successful": len(done),
        "failed": len(seen)-len(done), "missing": expected-len(seen),
        "startup_s": (ready_ns-process_ns)/1e9, "curve": curve,
    }


def check_c64(folder):
    c = CFG["synthetic"]
    prompts = json.loads((folder / "prompts.json").read_bytes())
    if prompts != json.loads((ROOT / CFG["synthetic"]["inputs"]).read_bytes()):
        raise ValueError("C64 prompts differ")
    all_rows = json.loads((folder / "events.json").read_bytes())
    rows = all_rows[c["first_index"]:]
    assert len(rows) == c["requests"] and all(r["index"] == i for i, r in enumerate(all_rows))
    assert all(len(r["token_ids"]) == 32 and r["done"] <= min(x["sent"] for x in rows)
               for r in all_rows[:c["first_index"]])
    stats, ticks = [], []
    for r in rows:
        ts = r["times"]
        n = len(r["token_ids"])
        if ts != sorted(ts) or len(ts) != n or n != c["output_tokens"]:
            raise ValueError(r["index"])
        stats.append(request_metrics(r["sent"], ts[0], ts[-1], r["done"], n))
        ticks.extend(ts)
    ticks.sort()
    assert len(ticks) == c["expected_output_tokens"]
    left, right = c["steady_global_token_ordinals"]
    a, b = ticks[left-1], ticks[right-1]
    begin, end = min(r["sent"] for r in rows), max(r["done"] for r in rows)
    return dict(requests=len(rows), output_tokens=len(ticks),
                id_sha256=hashlib.sha256(np.asarray([r["token_ids"] for r in rows], dtype="<u4").tobytes()).hexdigest(),
                steady_tps=(right-left)*1e9/(b-a), batch_tps=len(ticks)*1e9/(end-begin),
                effective_inflight=sum(max(0, min(r["done"], b)-max(r["sent"], a)) for r in rows)/(b-a),
                **{k: percentiles(r[k] for r in stats) for k in ("ttft_ms", "tpot_ms", "latency_ms")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check_c64(parser.parse_args().folder), indent=2))
