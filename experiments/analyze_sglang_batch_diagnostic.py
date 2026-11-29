"""Join streaming output to actual batch rows and compare first divergence logits."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path


MARKER = "[Ember batch diagnostic] "


def analyze(root):
    variants = {}
    arms = []
    for arm in sorted(root.glob("arm*-*")):
        rows = {}
        shapes = Counter()
        for line in (arm / "server.log").read_text(encoding="utf-8", errors="replace").splitlines():
            if MARKER not in line:
                continue
            record = json.loads(line.split(MARKER, 1)[1])
            shapes[(record["forward_mode"], record["batch_size"], record["can_run_graph"])] += 1
            for row in record["rows"]:
                key = (row["request_id"], row["output_position"])
                if key in rows:
                    raise ValueError(f"duplicate diagnostic row: {arm.name} {key}")
                rows[key] = {**row, "batch_size": record["batch_size"],
                             "forward_mode": record["forward_mode"],
                             "can_run_graph": record["can_run_graph"]}
        summary = json.loads((arm / "measure/summary.json").read_text(encoding="utf-8"))
        counts = Counter()
        prefill_counts = Counter()
        checked = 0
        for run in summary["runs"]:
            for request in run["requests"]:
                tokens = request["token_ids"]
                digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:12]
                counts[digest] += 1
                trace = []
                for position, token in enumerate(tokens):
                    row = rows[(request["request_id"], position)]
                    if token != row["argmax"]:
                        raise ValueError(f"output differs from captured argmax: {arm.name} {position}")
                    trace.append(row)
                    checked += 1
                variants.setdefault(digest, {"tokens": tokens, "examples": {}})
                variants[digest]["examples"].setdefault(arm.name, trace)
                prefill_counts[(trace[0]["batch_size"], digest)] += 1
        arms.append({"arm": arm.name, "variant_counts": dict(counts),
                     "variant_counts_by_prefill_size": [
                         {"prefill_size": size, "variant": variant, "count": n}
                         for (size, variant), n in sorted(prefill_counts.items())],
                     "tokens_joined_and_argmax_verified": checked,
                     "batch_shapes": [{"mode": mode, "size": size, "graph": graph, "count": n}
                                      for (mode, size, graph), n in sorted(shapes.items())]})
    if not arms or not variants:
        raise ValueError("no complete request evidence to analyze")
    comparisons = []
    for (a_id, a), (b_id, b) in itertools.combinations(variants.items(), 2):
        pos = next(i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y)
        alternatives = [a["tokens"][pos], b["tokens"][pos]]
        examples = []
        for vid, variant in ((a_id, a), (b_id, b)):
            for arm, trace in variant["examples"].items():
                row = trace[pos]
                score = dict(zip(row["top_ids"], row["top_logits"]))
                history = []
                for i, step in enumerate(trace[:pos + 1]):
                    shape = [step["forward_mode"], step["batch_size"],
                             step.get("batch_row"), step["can_run_graph"]]
                    if not history or history[-1]["shape"] != shape:
                        history.append({"from_token": i + 1, "through_token": i + 1,
                                        "shape": shape})
                    else:
                        history[-1]["through_token"] = i + 1
                examples.append({"variant": vid, "arm": arm, **row,
                                 "batch_history_to_divergence": history,
                                 "top1_minus_top2": row["top_logits"][0] - row["top_logits"][1],
                                 "alternatives_logits": {str(t): score.get(t) for t in alternatives}})
        comparisons.append({"variants": [a_id, b_id], "first_difference_one_based": pos + 1,
                            "tokens": alternatives, "examples": examples})
    return {"diagnostic_only": True, "arms": arms,
            "variant_tokens": {k: v["tokens"] for k, v in variants.items()},
            "first_divergences": comparisons}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(analyze(args.root), indent=2) + "\n", encoding="utf-8")
