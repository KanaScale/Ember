"""Join a representative live call trace with a fresh graph-63 SAVE archive.

Usage: python -m experiments.build_graph63_missing_recipes REF_JSON OLD_TRACE
       LIVE_JSON LIVE_TRACE OUTPUT
"""

import argparse
import json
from pathlib import Path

from ember.research.graph63_missing_calls import bind_trace


def build(reference, old_trace, live_graph, live_trace):
    for graph in (reference, live_graph):
        if len(graph["nodes"]) != 1095:
            raise ValueError("graph-63 node count changed")
    if live_trace["capture_index"] != 63 or live_trace["graph_nodes"] != 1095:
        raise ValueError("trace does not describe graph 63")
    if reference["dependencies"] != live_graph["dependencies"]:
        raise ValueError("live graph edge/PDL structure differs from reference")
    static = ("blockDimX", "blockDimY", "blockDimZ", "gridDimX", "gridDimY",
              "gridDimZ", "sharedMemBytes", "kernel_node_attrs", "func_attrs",
              "kernel_source_binary_hash")
    for old, new in zip(reference["nodes"], live_graph["nodes"]):
        if old["id"] != new["id"] or old["type"] != new["type"]:
            raise ValueError("live graph node identity changed")
        if old["type"] == "EventRecordNode" and (
                old["params"]["event_flags"] != new["params"]["event_flags"]):
            raise ValueError("live graph event flags changed")
        if old["type"] == "KernelNode":
            a, b = old["params"], new["params"]
            if any(a[key] != b[key] for key in static) or a["function_name"] != b["function_name"]:
                raise ValueError(f"live node {old['id']} launch/function changed")
            if [(p["offset"], p["size"]) for p in a["kernelParams"]] != [
                    (p["offset"], p["size"]) for p in b["kernelParams"]]:
                raise ValueError(f"live node {old['id']} ABI layout changed")
    live_trace = dict(live_trace)
    live_trace["node_functions"] = [
        n["params"].get("function_name", n["type"]) for n in live_graph["nodes"]
    ]
    calls = bind_trace(reference, old_trace, live_trace)
    return {"version": 1, "graph_index": 63, "status": "representative_semantic_recipes",
            "full_capture_used_on_representative": True,
            "target_rank_current_params_available": False,
            "calls": calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "old_trace", "live_graph", "live_trace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = build(*(json.loads(getattr(args, name).read_text()) for name in
                     ("reference", "old_trace", "live_graph", "live_trace")))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"verified {len(result['calls'])} representative missing-node recipes")


if __name__ == "__main__":
    main()
