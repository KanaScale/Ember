"""Fetch only the pinned public traces. Verify file length and official digest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/serving.json"
DATA = ROOT / "data"
RAW = DATA / "raw"
SOURCES = json.loads((DATA / "sources/sources.json").read_bytes())


def verify(path, source):
    size = path.stat().st_size
    if size != source["bytes"]:
        raise ValueError(f"{path}: expected {source['bytes']} bytes, found {size}")
    blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            blob.update(buf)
            sha.update(buf)
    actual = {"git_blob": blob.hexdigest(), "sha256": sha.hexdigest()}
    for key, value in actual.items():
        if key in source and source[key] != value:
            raise ValueError(f"{path}: {key} mismatch")
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing files with curl")
    args = parser.parse_args()
    size = sum(s["bytes"] for s in SOURCES)
    print(f"{len(SOURCES)} files, {size:,} bytes")
    if args.download:
        if size >= 2_000_000_000:
            raise SystemExit("Dataset reaches 2 GB. Download manually.")
        RAW.mkdir(exist_ok=True)
    lines = []
    for s in SOURCES:
        path = RAW / s["file"]
        if not path.exists() and args.download:
            part = path.with_name(path.name + ".part")
            if not part.exists() or part.stat().st_size < s["bytes"]:
                subprocess.run(["curl", "-fLsS", "--connect-timeout", "20", "--speed-limit", "1024",
                                "--speed-time", "30", "--max-filesize",
                                str(s["bytes"]), "-C", "-", "-o", str(part), s["url"]], check=True)
            digest = verify(part, s)
            os.replace(part, path)
        else:
            digest = verify(path, s)
        line = f"{digest}  {s['file']}"
        print(line, flush=True)
        lines.append(line)
    check = DATA / "sources/SHA256SUMS"
    if check.exists() and check.read_text().splitlines() != lines:
        raise ValueError("SHA256SUMS differs")
    check.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
