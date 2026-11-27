"""Inspect Foundry archive disk cost without importing CUDA or Foundry."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


GRAPH_JSON = re.compile(r"graph_\d+_decode_(\d+)\.json$")


def _category(name: str) -> str:
    if name == "fatbin_image_packed.img":
        return "kernel_image"
    if name == "fatbin_entrypoint_packed.txt":
        return "kernel_index"
    if GRAPH_JSON.fullmatch(name):
        return "graph_json"
    if name.endswith(".cugraph"):
        return "graph_binary"
    if name == "graph_manifest.json":
        return "graph_manifest"
    if name == "ember.json":
        return "ember_metadata"
    return "other"


def inspect_archive(directory: str | Path) -> dict:
    archive = Path(directory).resolve()
    if not archive.is_dir():
        raise FileNotFoundError(f"archive directory not found: {archive}")
    files = sorted(path for path in archive.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"archive is empty: {archive}")
    categories: dict[str, dict[str, int]] = defaultdict(lambda: {"bytes": 0, "files": 0})
    entries = []
    graphs = []
    for path in files:
        name = path.relative_to(archive).as_posix()
        size = path.stat().st_size
        category = _category(path.name)
        categories[category]["bytes"] += size
        categories[category]["files"] += 1
        entries.append({"name": name, "bytes": size, "category": category})
        match = GRAPH_JSON.fullmatch(path.name)
        if match:
            graph = json.loads(path.read_text())
            graphs.append({
                "name": name,
                "batch_bucket": int(match.group(1)),
                "nodes": len(graph.get("nodes", [])),
                "dependencies": len(graph.get("dependencies", [])),
            })
    total = sum(entry["bytes"] for entry in entries)
    manifest = archive / "graph_manifest.json"
    topology_groups = None
    if manifest.is_file():
        topology_groups = len(json.loads(manifest.read_text()).get("topology_groups", []))
    ember = archive / "ember.json"
    compatibility = None
    if ember.is_file():
        saved = json.loads(ember.read_text()).get("compatibility", {})
        compatibility = {
            key: saved.get(key)
            for key in ("attention_backend", "max_batch", "max_context", "dtype", "torch", "cuda")
            if key in saved
        }
    return {
        "archive": str(archive),
        "total_bytes": total,
        "categories": {
            category: {**values, "share": values["bytes"] / total}
            for category, values in sorted(categories.items())
        },
        "files": entries,
        "graphs": sorted(graphs, key=lambda graph: graph["batch_bucket"]),
        "topology_groups": topology_groups,
        "compatibility": compatibility,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", help="existing Foundry archive directories")
    parser.add_argument("--output", help="write the JSON report to this path")
    args = parser.parse_args()
    report = {"archives": [inspect_archive(path) for path in args.archives]}
    data = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(data)
    print(data)


if __name__ == "__main__":
    main()
