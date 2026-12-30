"""CPU planning estimates, not benchmark results. All times are seconds."""

import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from statistics import mean

from datasets import DATA, ROOT, SOURCES
from model_default import CONFIG as CFG
from model_default import model_default
from workloads import MOON, load

PLAN = CFG["planning"]
STARTUP = ROOT.parent / "01-end-to-end"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rates(row, segments, processes, warmup):
    arm = row["group"]
    chosen = [s for s in segments if s["group"] == arm and int(s["segment"]) in PLAN["reference_segments"]]
    assert len(chosen) == len(PLAN["reference_segments"])
    assert all(int(s["first_tokens"]) == int(s["last_tokens"]) == 0 for s in chosen)
    decode = (
        sum(int(s["count"]) for s in chosen)
        * 1e9
        / sum(int(s["end_ns"]) - int(s["start_ns"]) for s in chosen)
    )
    prefill = int(row["input_tokens"]) / (float(row["batch_s"]) - int(row["output_tokens"]) / decode)
    prime = next(float(r["process_to_exit_ms"]) / 1000 for r in warmup if r["run"] == arm + "w")
    pair = [r for r in processes if r["run"] in (arm + "sl", arm + "ls")]
    assert len(pair) == 2
    return {
        "group": arm,
        "engine": row["engine"],
        "prefill_tps": prefill,
        "decode_tps": decode,
        "prime_s": prime,
        "ready_s": mean(float(r["ready_ms"]) for r in pair) / 1000,
        "process_s": mean(float(r["process_to_exit_ms"]) for r in pair) / 1000,
        "kv_tokens": int(row["kv_tokens"]),
        "peak_streams": int(row["peak_streams"]),
    }


def jobs(rows, moon):
    # An LRU of full, parent-qualified 512-token blocks approximates cache
    # locality. Credit only a continuous prefix and leave one input token.
    page = CFG["production"]["hash_block_tokens"]
    trie, cache = {}, OrderedDict()
    work = []
    for r in rows:
        x, y = int(r["input_tokens"]), int(r["output_tokens"])
        trace = r["trace"]
        hits = 0
        if trace in MOON:
            hashes = moon[trace][int(r["row"])]
            parent = 0
            for i, block in enumerate(hashes[: (x - 1) // page]):
                parent = trie.setdefault((parent, block), len(trie) + 1)
                if parent in cache and hits == i * page:
                    hits += page
                cache[parent] = None
                cache.move_to_end(parent)
                if len(cache) * page > PLAN["prefix_lru_tokens"]:
                    cache.popitem(last=False)
        work.append((int(r.get("offset_ms", 0)) / 1000, x, y, hits))
    return work


def costs(work, rate, mode):
    # Convert the output-weighted KV footprint to an approximate concurrent
    # decode batch. The reference rate already includes its observed batch size.
    out = sum(y for _, _, y, _ in work)
    length = sum(y * (x + (y - 1) / 2) for _, x, y, _ in work) / out
    slots = min(rate["peak_streams"], rate["kv_tokens"] / length)
    decode = rate["decode_tps"] * slots / rate["peak_streams"]
    normal = stress = 0.0
    for arrival, x, y, hits in work:
        factor = (
            PLAN["long_prefill_cost_multiplier"]
            if x + y > CFG["synthetic"]["measurement"]["max_context"]
            else 1
        )
        normal = max(normal, arrival) + (x - hits) * factor / rate["prefill_tps"] + y / decode
        stress = (
            max(stress, arrival)
            + x * PLAN["stress_prefill_cost_multiplier"] / rate["prefill_tps"]
            + y * PLAN["stress_decode_cost_multiplier"] / decode
        )
    window = CFG["online"]["window_ms"] / 1000 if mode == "online" else 0
    wall = rate["prime_s"] + rate["process_s"]
    return {
        "requests": len(work),
        "input_tokens": sum(x for _, x, _, _ in work),
        "output_tokens": out,
        "prefix_proxy": sum(h for _, _, _, h in work),
        "max_total": max(x + y for _, x, y, _ in work),
        "decode_slots": round(slots, 2),
        "service_s": round(max(window, normal), 3),
        "drain_s": round(max(0, normal - window), 3) if window else "",
        "pre_popen_to_last_s": round(rate["ready_s"] + normal, 3) if mode == "offline" else "",
        "wall_s": round(wall + max(normal, window), 3),
        "stress_s": round(wall + max(stress, window), 3),
    }


def estimate(folder, out):
    segments = read(DATA / "c64/segments.csv")
    processes, warmup = read(STARTUP / "processes.csv"), read(STARTUP / "warmup.csv")
    engines = [rates(r, segments, processes, warmup) for r in read(DATA / "c64/summary.csv")]
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, file = line.split()
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unverified sample: {file}")
    meta = json.loads((folder / "metadata.json").read_bytes())
    if (
        meta["config_sha256"] != CFG["engine"]["model_config_sha256"]
        or meta["max_position_embeddings"] != model_default()
    ):
        raise ValueError("Sample and checkpoint disagree")
    windows = read(folder / Path(CFG["online"]["manifest"]).name)
    moon = {s["id"]: load(s)["hash_ids"].to_dict() for s in SOURCES if s["id"] in MOON[:2]}
    details, schedule = [], []
    version = meta["policy"]
    loads = {}
    for name in CFG["offline"]["sample_sizes"]:
        loads["offline", name] = jobs(read(folder / f"{name}.csv"), moon)
    for trace in CFG["production"]["traces"]:
        loads["online", trace] = jobs([r for r in windows if r["trace"] == trace], moon)
    for rate in engines:
        total = dict(set=version, **{k: round(v, 3) if isinstance(v, float) else v for k, v in rate.items()})
        for mode in ("offline", "online"):
            cells = []
            for (kind, name), work in loads.items():
                if mode != kind:
                    continue
                cell = dict(
                    set=version, group=rate["group"], mode=mode, dataset=name, **costs(work, rate, mode)
                )
                cells.append(cell)
                details.append(cell)
            for key in ("wall_s", "stress_s"):
                total[f"{mode}_{key}"] = round(sum(r[key] for r in cells), 3)
        for key in ("wall_s", "stress_s"):
            total[key] = round(total["offline_" + key] + total["online_" + key], 3)
        schedule.append(total)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "costs.csv", details)
    save(out / "schedule.csv", schedule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="Read an alternate manifest directory")
    parser.add_argument("--out", type=Path, help="Write only the two planning CSVs here")
    args = parser.parse_args()
    estimate(args.folder or ROOT / CFG["offline"]["directory"],
             args.out or args.folder or (ROOT / PLAN["schedule"]).parent)
