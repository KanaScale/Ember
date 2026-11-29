"""Require controlled execution shapes and exact outputs across independent arms."""
import argparse
from collections import Counter
import json
from pathlib import Path


MARKER = "[Ember batch diagnostic] "


def read_arm(arm):
    summary = json.loads((arm / "measure/summary.json").read_text(encoding="utf-8"))
    if not summary["all_passed"] or not summary["cases"]:
        raise ValueError(f"incomplete suite: {arm.name}")
    rows = {}
    for line in (arm / "server.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if MARKER not in line:
            continue
        event = json.loads(line.split(MARKER, 1)[1])
        for row in event["rows"]:
            key = (row["request_id"], row["output_position"])
            if key in rows:
                raise ValueError(f"duplicate trace row: {key}")
            rows[key] = (event["forward_mode"], event["batch_size"], row["batch_row"], event["can_run_graph"])
    compared = {}
    first_repeats = {}
    repeat_differences = []
    tokens = eos = 0
    shapes = Counter()
    for case in summary["cases"]:
        size = len(case["prompts"])
        decode_sizes = set()
        if len(case["requests"]) != size:
            raise ValueError("request count differs from submitted batch")
        for index, request in enumerate(case["requests"]):
            rid = request["request_id"]
            ids = request["token_ids"]
            trace = [rows[(rid, pos)] for pos in range(len(ids))]
            if trace[0][0] != "EXTEND" or trace[0][1] != size or trace[0][3]:
                raise ValueError(f"prefill was not the requested single eager batch: {rid} {trace[0]}")
            if any(mode != "DECODE" or not graph or bs > size for mode, bs, row, graph in trace[1:]):
                raise ValueError(f"unexpected decode execution: {rid}")
            if case["ignore_eos"] and any(bs != size for _, bs, _, _ in trace):
                raise ValueError(f"fixed-length batch was split: {rid}")
            decode_sizes.update(bs for mode, bs, _, _ in trace if mode == 'DECODE')
            key = f"{case['key']}/r{case['run']}/i{index}"
            if key in compared:
                raise ValueError(f"duplicate case key: {key}")
            compared[key] = dict(prompt=case["prompts"][index], tokens=ids,
                                 finish_reason=request["finish_reason"], trace=trace)
            repeat_key = f"{case['key']}/i{index}"
            if repeat_key in first_repeats and first_repeats[repeat_key] != compared[key]:
                repeat_differences.append(key)
            first_repeats.setdefault(repeat_key, compared[key])
            tokens += len(ids)
            eos += request["finish_reason"]["type"] == "stop"
            shapes.update(trace)
        if not set(case.get('expected_decode_sizes', [])).issubset(decode_sizes):
            raise ValueError(f"expected decode transition missing: {case['key']} {decode_sizes}")
    return compared, dict(arm=arm.name, cases=len(summary["cases"]), requests=len(compared),
                          tokens=tokens, eos_completions=eos,
                          repeat_differences=repeat_differences,
                          execution_shapes=[dict(mode=m, size=s, row=r, graph=g, count=n)
                                            for (m, s, r, g), n in sorted(shapes.items())])


def analyze(root):
    paths = sorted(root.glob("arm*-*"))
    if len(paths) < 2:
        raise ValueError("at least two independent arms required")
    baseline, first = read_arm(paths[0])
    summaries = [first]
    comparisons = []
    for path in paths[1:]:
        current, stats = read_arm(path)
        if current.keys() != baseline.keys():
            raise ValueError("workload keys differ")
        differences = []
        for key, expected in baseline.items():
            actual = current[key]
            if actual != expected:
                differences.append(dict(case=key, output_equal=actual["tokens"] == expected["tokens"],
                                        shape_equal=actual["trace"] == expected["trace"],
                                        finish_equal=actual["finish_reason"] == expected["finish_reason"],
                                        prompt_equal=actual["prompt"] == expected["prompt"]))
        comparisons.append(dict(arm=path.name, reference=paths[0].name,
                                exact_matches=len(current) - len(differences), differences=differences))
        summaries.append(stats)
    return dict(all_passed=all(not c["differences"] for c in comparisons)
                and all(a["eos_completions"] > 0 and not a["repeat_differences"] for a in summaries),
                timings_valid_for_performance=False, arms=summaries, comparisons=comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": result["all_passed"], "arms": len(result["arms"]),
                      "differences": [len(c["differences"]) for c in result["comparisons"]]}))
    raise SystemExit(0 if result['all_passed'] else 1)
