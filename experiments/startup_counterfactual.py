"""Qwen3-32B TP4 startup controls. Apply startup_counterfactual.patch on h20 first."""
import json
from pathlib import Path
import time


def boundary(archive, base):
    # Use the ordinary first graph's allocator metadata, not the Ember init record.
    first = json.loads((archive / "graph_0_decode_1.json").read_bytes())
    return first["allocator_events"]["start_base_addr"] - base


def validate_span(record, target):
    # Offline applicability check only. Do not replay or pass any events to LOAD.
    memory = record["restore_init_plan"]["memory"]
    pos = memory["start_offset"]
    base = record["compatibility"]["configuration"]["base_addr"]
    for event in memory["events"]["events"]:
        if event["type"] != "alloc" or event["ptr"] != base + pos or event["size"] <= 0:
            raise ValueError("non-contiguous or non-allocation event")
        pos += event["size"]
    if not memory["start_offset"] < pos == memory["end_offset"] == target < record["final_alloc_offset"]:
        raise ValueError("unsupported first capture boundary")
    return pos - memory["start_offset"]


def substitute(graphs, compatibility, record, weights, study):
    import foundry
    ops = foundry.ops
    stats = graphs.materialize_seconds
    before = ops.get_current_alloc_offset()
    stats["before_init"] = before
    # As in ordinary Foundry LOAD, overlap graph building with real warmup.
    pending = graphs._start_restore_foundry(compatibility, record=record)
    if ops.get_current_alloc_offset() != before:
        raise ValueError("range preallocation moved the cursor")
    stage = time.perf_counter()
    if study == "span":
        # _start_restore_foundry has already mapped [before, final).
        target = boundary(graphs.archive, compatibility["configuration"]["base_addr"])
        if not before < target < record["final_alloc_offset"]:
            raise ValueError("invalid first capture boundary")
        ops.set_current_alloc_offset(target)
        if ops.get_current_alloc_offset() != target:
            raise RuntimeError("failed to reserve prefix")
        stats["span_seconds"] = time.perf_counter() - stage
        stats["warmup_forward_calls"] = 0
    elif study in ("warm", "short"):
        weights.finish_transfer()
        stats["weight_wait"] = time.perf_counter() - stage
        stage = time.perf_counter()
        if study == "warm":
            graphs._warmup()
            stats["warmup_forward_calls"] = len(graphs.entries)
            stats["prefill_graph_warmups"] = len(graphs.prefill_graphs.entries)
        else:
            graphs._warmup([graphs.entries[max(graphs.entries)]])
            graphs.prefill_startup_warmup()
            stats["warmup_forward_calls"] = 1
            stats["prefill_graph_warmups"] = 0
        stats["warmup"] = time.perf_counter() - stage
        target = boundary(graphs.archive, compatibility["configuration"]["base_addr"])
    else:
        raise ValueError(study)
    stats["after_init"] = ops.get_current_alloc_offset()
    if stats["after_init"] != target:
        raise RuntimeError(f"{study} ended at {stats['after_init']}, first capture starts at {target}")
    return pending


def main():
    import argparse
    import signal
    from experiments import startup_fairness as bench

    parser = argparse.ArgumentParser()
    parser.add_argument("claim")
    parser.add_argument("study", choices=("warm", "short", "span", "full"))
    parser.add_argument("name")
    args = parser.parse_args()
    bench.OUT = bench.RUNS / "startup-counterfactual-20261214"
    original = bench.prepare

    def prepare(folder, arm, claim):
        cmd, env, archive, files, expected, spec = original(folder, arm, claim)
        assert bench.read(archive / "complete.json")
        root = Path(__file__).resolve()
        files.extend([root, root.with_suffix(".patch")])
        receipt = bench.read(folder / "command.json")
        receipt["env"]["EMBER_STUDY_INIT"] = env["EMBER_STUDY_INIT"] = args.study
        bench.write(folder / "command.json", receipt)
        for rank in range(4):
            path = archive / f"rank_{rank}"
            record = bench.read(path / "ember.json")
            target = boundary(path, record["compatibility"]["configuration"]["base_addr"])
            print(rank, "qualified span", validate_span(record, target), flush=True)
        return cmd, env, archive, files, expected, spec

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    bench.prepare = prepare
    bench.run(args.name, "E", args.claim)
    path = bench.OUT / args.name
    summary = bench.read(path / "summary.json")
    assert not summary["text_misses"] and not summary["mismatches"]
    report = bench.read(path / "engine.json")
    for rank in report["rank_startup"]:
        m = rank["graph_materialize"]
        assert m["study"] == args.study and ("init_plan_restore" in m) == (args.study == "full")
        assert len(m["bucket_restored_seconds"]) == 10


if __name__ == "__main__":
    main()
