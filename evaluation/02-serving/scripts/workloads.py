"""CPU-only trace preparation. No checkpoint or GPU is needed for the public traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import DATA, RAW, SOURCES, verify

CAPS = (4096, 40960, 131072)
MOON = ("conversation", "toolagent", "synthetic")
LABELS = {"azure": "Azure LMM", "conversation": "Mooncake · Conversation",
          "toolagent": "Mooncake · Tool & Agent", "synthetic": "Mooncake · Synthetic",
          "burst1": "BurstGPT 1", "burst2": "BurstGPT 2", "burst3": "BurstGPT 3"}


def load(source):
    name, path = source["id"], RAW / source["file"]
    verify(path, source)
    if name in MOON:
        with path.open(encoding="utf8") as f:
            df = pd.DataFrame.from_records(json.loads(line) for line in f)
        assert (df.hash_ids.map(len) == (df.input_length + 511) // 512).all()
        df = df.rename(columns={"timestamp": "time_ms", "input_length": "x", "output_length": "y"})
    elif name == "azure":
        df = pd.read_csv(path).rename(columns={"ContextTokens": "x", "GeneratedTokens": "y"})
        times = pd.to_datetime(df.pop("TIMESTAMP"), utc=True, format="ISO8601")
        df["time_ms"] = ((times - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))
    else:
        df = pd.read_csv(path, usecols=["Timestamp", "Request tokens", "Response tokens", "Total tokens"])
        df = df.rename(columns={"Request tokens": "x", "Response tokens": "y"})
        assert (df.pop("Total tokens") == df.x + df.y).all()
        df["time_ms"] = (df.pop("Timestamp") * 1000).round()
    for key in ("x", "y", "time_ms"):
        a = df[key]
        if a.isna().any() or (a < 0).any() or (a != a.astype("int64")).any():
            raise ValueError(f"Invalid {name} {key}")
        df[key] = a.astype("int64")
    df.index = pd.RangeIndex(1, len(df) + 1, name="row")
    if not df.time_ms.is_monotonic_increasing:
        df = df.sort_values("time_ms", kind="stable")
    return df


def eligible(df, cap=None):
    mask = (df.x > 0) & (df.y > 0)
    if cap is not None:
        mask &= df.x + df.y <= cap
    return df.loc[mask]


def input_ids(trace, row, n, hashes=None):
    """Rebuild token IDs on demand. Namespace hashes by file, never by Session ID."""
    def block(key, length):
        # SHAKE gives deterministic bytes without depending on a generator version.
        seed = f"ember-2.6-v1/{trace}/{key}".encode("ascii")
        return np.frombuffer(hashlib.shake_256(seed).digest(2 * length), dtype="<u2").astype(np.int32) + 256
    if trace in MOON:
        if hashes is None or len(hashes) != math.ceil(n / 512):
            raise ValueError("Mooncake blocks missing")
        return np.concatenate([block(f"block/{h}", min(512, n - 512 * i))
                               for i, h in enumerate(hashes)]).tolist()
    return block(f"request/{row}", n).tolist()


def describe(source, df):
    name = source["id"]
    positive = eligible(df)
    row = dict(trace=name, raw=len(df), zero_output=int((df.y == 0).sum()),
               zero_input_only=int(((df.x == 0) & (df.y > 0)).sum()), positive=len(positive),
               images_raw=int((df.NumImages > 0).sum()) if name == "azure" else "",
               first_ms=int(df.time_ms.min()), last_ms=int(df.time_ms.max()))
    for key, a in (("input", positive.x), ("output", positive.y), ("total", positive.x + positive.y)):
        row[key + "_tokens"] = int(a.sum())
        for p in (50, 95, 99, 100):
            row[f"{key}_p{p}"] = round(float(a.quantile(p/100, interpolation="linear")), 3)
    assert row["raw"] == row["zero_output"] + row["zero_input_only"] + row["positive"]
    cov = []
    for cap in (*CAPS, None):
        d = positive if cap is None else eligible(df, cap)
        first = d.iloc[0]
        ids = input_ids(name, int(d.index[0]), int(first.x), first.get("hash_ids"))
        assert len(ids) == first.x and min(ids) >= 256 and max(ids) < 151643
        idx = d.index.to_numpy(dtype="<i8")
        cov.append(dict(trace=name, context=cap or "all", requests=len(d),
                        excluded_long=len(positive)-len(d), coverage_pct=round(100*len(d)/len(positive), 4),
                        input_tokens=int(d.x.sum()), output_tokens=int(d.y.sum()),
                        output_one=int((d.y == 1).sum()),
                        row_order_sha256=hashlib.sha256(idx.tobytes()).hexdigest()))
    if name == "synthetic":
        return row, cov, None
    # Select by position, before applying a deployment-specific context cap.
    start = int(positive.time_ms.iloc[len(positive) // 2]) - 150_000
    window = positive.loc[(positive.time_ms >= start) & (positive.time_ms < start + 300_000)]
    req = window[["time_ms", "x", "y"]].reset_index()
    req.columns = ["row", "time_ms", "input_tokens", "output_tokens"]
    req.insert(0, "trace", name)
    req["offset_ms"] = req.time_ms - start
    req["fits_4096"] = (req.input_tokens + req.output_tokens <= 4096).astype(int)
    req["fits_40960"] = (req.input_tokens + req.output_tokens <= 40960).astype(int)
    req["input_sha256"] = [
        hashlib.sha256(np.array(input_ids(name, r.Index, r.x, getattr(r, "hash_ids", None)),
                                dtype="<u4").tobytes()).hexdigest()
        for r in window.itertuples()]
    return row, cov, req


def artificial(tokenizer_path):
    from tokenizers import Tokenizer
    path = DATA / "inputs/c64/prompts.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "bc8e47045c26e20b94bdb75a01fe6713761ef92a4b76639d148f3daf728d23c6"
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prompts = json.loads(path.read_bytes())
    assert len(prompts) == 133 and len(set(prompts[5:])) == 128
    rows, pages = [], set()
    for i, text in enumerate(prompts):
        ids = tokenizer.encode(text).ids
        warm = i < 5
        if not warm:
            assert len(ids) == 2048
            pages.add(tuple(ids[:16]))
        rows.append(dict(index=i, phase="warmup" if warm else "measure", input_tokens=len(ids),
                         output_tokens=32 if warm else 1024, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                         ids_sha256=hashlib.sha256(np.array(ids, dtype="<u4").tobytes()).hexdigest()))
    assert len(pages) == 128
    pd.DataFrame(rows).to_csv(DATA / "inputs/c64/artificial.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="Check the C64 fixture only, using Qwen3 tokenizer.json")
    args = parser.parse_args()
    if args.tokenizer:
        artificial(args.tokenizer)
    else:
        rows, coverage, windows = [], [], []
        for source in SOURCES:
            row, counts, window = describe(source, load(source))
            print(row["trace"], row["raw"], row["positive"], flush=True)
            rows.append(row)
            coverage.extend(counts)
            if window is not None:
                windows.append(window)
        pd.concat(windows, ignore_index=True).to_csv(DATA / "sources/online.csv", index=False, lineterminator="\n")
        for name, items in [("profile", rows), ("coverage", coverage)]:
            pd.DataFrame(items).to_csv(DATA / "sources" / f"{name}.csv", index=False, lineterminator="\n")
