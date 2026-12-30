"""Freeze offline traces, retaining original lengths, source rows and Mooncake prefix IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import ROOT, SOURCES
from model_default import CONFIG, ENGINE, model_default
from workloads import MOON, eligible, input_ids, load

CFG = CONFIG["offline"]
VOLUMES = ["burst1", "burst2", "burst3"]


def quotas(counts):
    n = sum(counts.values())
    numerators = {v: CFG["sample_sizes"]["burst"] * k for v, k in counts.items()}
    result = {v: a // n for v, a in numerators.items()}
    order = sorted(counts, key=lambda v: -(numerators[v] % n))
    for v in order[: CFG["sample_sizes"]["burst"] - sum(result.values())]:
        result[v] += 1
    return result


def choose(trace, pool, n):
    if len(pool) < n:
        raise ValueError(f"{trace}: only {len(pool)} of {n} requests available")
    if trace in MOON:
        start = (len(pool) - n) // 2
        return pool.iloc[start : start + n]
    # Stable ties retain (time_ms, original row). Equal-mass systematic sampling
    # avoids selecting every rare length bin with equal probability.
    x, y = pool.x.to_numpy(), pool.y.to_numpy()
    order = np.lexsort((y, np.floor(np.log2(x)).astype(int), np.floor(np.log2(y)).astype(int)))
    positions = (2 * np.arange(n) + 1) * len(pool) // (2 * n)
    return pool.iloc[np.sort(order[positions])]


def manifest(trace, sample):
    rows = []
    for r in sample.itertuples():
        hashes = getattr(r, "hash_ids", None)
        ids = np.asarray(input_ids(trace, r.Index, r.x, hashes), dtype="<u4")
        assert len(ids) == r.x
        rows.append(
            (
                trace,
                r.Index,
                r.time_ms,
                r.x,
                r.y,
                hashlib.sha256(ids.tobytes()).hexdigest(),
                json.dumps(hashes, separators=(",", ":")) if hashes is not None else "",
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "trace",
            "row",
            "time_ms",
            "input_tokens",
            "output_tokens",
            "input_sha256",
            "hash_ids",
        ],
    )


def describe(trace, positive, pool, sample):
    result = {
        "trace": trace,
        "positive": len(positive),
        "eligible": len(pool),
        "excluded": len(positive) - len(pool),
        "request_coverage_pct": round(100 * len(pool) / len(positive), 5),
        "selected": len(sample),
    }
    for key, col in [("input", "x"), ("output", "y")]:
        a, b = pool[col], sample[col]
        result[key + "_positive_tokens"] = int(positive[col].sum())
        result[key + "_eligible_tokens"] = int(a.sum())
        result[key + "_coverage_pct"] = round(100 * a.sum() / positive[col].sum(), 5)
        result[key + "_tokens"] = int(b.sum())
        result[key + "_mean_delta_pct"] = round(100 * (b.mean() / a.mean() - 1), 3)
        for p in (50, 99):
            result[f"{key}_pool_p{p}"] = round(float(a.quantile(p / 100)), 2)
            result[f"{key}_sample_p{p}"] = round(float(b.quantile(p / 100)), 2)
    lengths = sample.x + sample.y
    result.update(
        max_total=int(lengths.max()),
        output_one=int((sample.y == 1).sum()),
    )
    return result


def prepare(out, live=False):
    cap = model_default(live)
    out.mkdir(parents=True, exist_ok=True)
    windows = pd.read_csv(ROOT / CONFIG["online"]["source_windows"])
    online = windows.loc[windows.input_tokens + windows.output_tokens <= cap]
    online = online.drop(columns=online.filter(regex="^fits_").columns)
    excluded, parts, stats, burst = [], [], [], {}

    def sample(trace, positive, pool, n):
        selection = choose(trace, pool, n)
        row = describe(trace, positive, pool, selection)
        row["window_positive"] = int((windows.trace == trace).sum())
        row["window_eligible"] = int((online.trace == trace).sum())
        stats.append(row)
        parts.append(manifest(trace, selection))

    for source in SOURCES:
        trace = source["id"]
        if trace not in CONFIG["production"]["traces"]:
            continue
        positive = eligible(load(source))
        keep = positive.x + positive.y <= cap
        dropped = positive.loc[~keep, ["time_ms", "x", "y"]].reset_index()
        dropped.insert(0, "trace", trace)
        dropped["in_window"] = dropped.row.isin(windows.loc[windows.trace == trace, "row"]).astype(int)
        excluded.append(dropped.rename(columns={"x": "input_tokens", "y": "output_tokens"}))
        if trace in VOLUMES:
            burst[trace] = (positive, keep)
        else:
            sample(trace, positive, positive.loc[keep], CFG["sample_sizes"][trace])

    counts = quotas({v: int(burst[v][1].sum()) for v in VOLUMES})
    for trace in VOLUMES:
        positive, keep = burst.pop(trace)
        sample(trace, positive, positive.loc[keep], counts[trace])

    files = []

    def write(name, frame):
        path = out / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        files.append(path)

    data = pd.concat(parts, ignore_index=True)
    for name, n in CFG["sample_sizes"].items():
        frame = data[data.trace.isin(VOLUMES) if name == "burst" else data.trace == name]
        frame = frame.sort_values(["time_ms", "trace", "row"], ignore_index=True)
        assert len(frame) == n and not frame.duplicated(["trace", "row"]).any()
        frame.insert(0, "request", np.arange(1, n + 1))
        write(name, frame)
        print(name, n, int(frame.input_tokens.sum()), int(frame.output_tokens.sum()))
    write("online", online)
    write("stats", pd.DataFrame(stats))
    missed = pd.concat(excluded, ignore_index=True)
    assert len(online) + missed.in_window.sum() == len(windows) == CONFIG["online"]["all_positive_requests"]
    write("excluded", missed)
    metadata = {
        "model": CONFIG["environment"]["model"],
        "config_sha256": ENGINE["model_config_sha256"],
        "policy": ENGINE["context_policy"],
        "max_position_embeddings": cap,
        "eligible": "positive input and output, input + output <= checkpoint max_position_embeddings",
        "truncate": False,
        "sampling": CFG["sampling"],
        "sample_sizes": CFG["sample_sizes"],
        "source_manifest_sha256": hashlib.sha256(
            (ROOT / CONFIG["production"]["sources"]).read_bytes()
        ).hexdigest(),
        "source_windows_sha256": hashlib.sha256(
            (ROOT / CONFIG["online"]["source_windows"]).read_bytes()
        ).hexdigest(),
    }
    path = out / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8", newline="\n")
    files.append(path)
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(files)),
        encoding="ascii",
        newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / CFG["directory"])
    parser.add_argument("--live", action="store_true", help="Verify and use the h20 checkpoint")
    args = parser.parse_args()
    prepare(args.out, args.live)
