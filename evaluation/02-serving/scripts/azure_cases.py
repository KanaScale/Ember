"""Bind Azure deployment settings for the Ember replays. The default only prepares CPU inputs."""
import argparse
from bisect import bisect_right
import json
import signal
import sys

import run_offline as replay


BASE, TRACE = replay.BASE, replay.OUT
CASES = {
    "V": {},
    "A-rows": dict(mixed_fa2_policy="rows"),
    "A-auto": dict(mixed_fa2_policy="auto"),
    "A-split": dict(mixed_fa2_policy="split"),
    "B-1": dict(fa3_decode_splits=1),
    "B-shared-1": dict(fa3_decode_splits=1, fa3_decode_schedule="step"),
    "B-32": dict(fa3_decode_splits=32),
    "B-copy": dict(fa3_decode_splits=32, fa3_query_view=False),
    "B-view": dict(fa3_decode_splits=32, fa3_query_view=True),
    "B-pdl": dict(fa3_decode_splits=32, fa3_query_view=True, decode_reduce_pdl=True),
    # Same graph settings as B-pdl, a separate SAVE for the dense VMM page copy change.
    "B-packed": dict(fa3_decode_splits=32, fa3_query_view=True, decode_reduce_pdl=True),
}


def decode_settings(case):
    # Assert the intended treatment independently of config defaults.
    return ("layer" if case == "B-1" else "step", CASES[case]["fa3_decode_splits"])


def drain_probes():
    """Freeze the histories just as the original B replay reaches two and one live rows."""
    source = TRACE / "B-run/events.json"
    digest = replay.sha(source)
    assert digest == "2819b236828e560b9c7483930e90f14cc1c4dda04761c4c73c0bcd4cfba12579"
    rows = sorted(replay.read(source), key=lambda r: r["done"])
    assert len(rows) == 4096 and [r["request"] for r in rows[-3:]] == [4036, 2405, 3628]
    batches = []
    for live in (2, 1):
        boundary = rows[-live - 1]["done"]
        batch = []
        for r in rows[-live:]:
            n = bisect_right(r["times"], boundary)
            assert 0 < n <= len(r["ids"]) - 192
            batch.append(dict(source=r["request"], prefix=r["ids"][:n]))
        batches.append(batch)
    return dict(events_sha256=digest, batches=batches, outputs=192)


def inspect_archive(case, archive):
    """Inspect the saved graph, without loading CUDA or running the model."""
    schedule, splits = decode_settings(case)
    shared = schedule == "step"
    config = replay.read(archive / "complete.json")["identity"]["configuration"]
    assert config["operator_backend"] == "vllm" and config["world_size"] == len(replay.GPU)
    assert (config.get("fa3_decode_schedule", "layer"), config.get("fa3_decode_splits", 1)) == (schedule, splits)
    view = CASES[case].get("fa3_query_view", False)
    assert config.get("fa3_query_view", False) == view
    pdl = CASES[case].get("decode_reduce_pdl", False)
    assert config.get("decode_reduce_pdl", False) == pdl
    rows = []
    for rank in range(config["world_size"]):
        root = archive / f"rank_{rank}"
        record = replay.read(root / "ember.json")
        resources = record["execution_resources"]
        contract = resources["contracts"]["decode_attention"]
        assert resources["contracts"]["decode_reduce_norm"]["enable_pdl"] == pdl
        owner = resources["contracts"]["prefill_qkv_prepare"]["query_owner"]
        assert owner == ("packed-qkv" if view else "private-copy")
        assert (contract.get("schedule", "layer"), contract["num_splits"]) == (schedule, splits)
        layers = len(replay.read(root / "execution-image.json")["blocks"])
        assert layers and sorted(map(int, record["buffers"])) == config["decode_buckets"]
        for index, bucket in enumerate(config["decode_buckets"]):
            graph = replay.read(root / f"graph_{index}_decode_{bucket}.json")
            names = [n["params"].get("function_name", "") for n in graph["nodes"] if n["type"] == "KernelNode"]
            prepare = sum("prepare_varlen_num_blocks" in name for name in names)
            # FlashAttnFwdCombine is a separate reduction, not another attention layer.
            forward = sum("FlashAttnFwdSm" in name for name in names)
            combine = sum("FlashAttnFwdCombine" in name for name in names)
            bound = bool(record["buffers"][str(bucket)].get("scheduler_metadata"))
            declared = f"decode.{bucket}.scheduler_metadata" in resources["views"]
            row = dict(rank=rank, bucket=bucket, prepare=prepare, forward=forward,
                       combine=combine, bound=bound, declared=declared)
            if bound != shared or declared != shared or prepare != (0 if shared else layers) or forward != layers:
                raise ValueError(f"{case} unexpected FA3 graph: {row}")
            rows.append(row)
    return dict(case=case, schedule=schedule, splits=splits, graphs=rows)


def bind(case):
    """Reuse the original driver, input bytes and process environment."""
    g = case[0]
    if g == "V":
        replay.BASE, replay.OUT = BASE, TRACE
        return g, "-p0"
    root = BASE / "azure-p0" / case
    ref, dest = BASE / "c64" / g, root / "c64" / g
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(replay.read(ref / "config.json"), **CASES[case])
    path = dest / "config.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(cfg, f)
    assert replay.read(path) == cfg
    links = {dest / "command.json": ref / "command.json"}
    # A reuses its original archive and SAVE control. B needs distinct graph archives.
    replay.BASE = root
    replay.OUT = TRACE if g == "A" else root / "azure"
    tag = "-p0-" + case[2:] if g == "A" else ""
    if g == "B":
        replay.OUT.mkdir(exist_ok=True)
        for name in ("azure.u32", "input.json", "foundry.toml"):
            links[replay.OUT / name] = TRACE / name
    for dst, src in links.items():
        if not dst.exists():
            dst.symlink_to(src.resolve(strict=True))
        assert dst.samefile(src)
    return g, tag


def verify_check(case, path):
    """Gate full replay on the controlled long decode as well as C64."""
    def longest(folder):
        return next(r for r in replay.read(folder / "events.json") if r["request"] == -1)

    control = longest(TRACE / (case[0] + "-check"))
    actual = longest(path)
    times = actual["times"]
    assert actual["ids"] == control["ids"] and len(times) == len(control["ids"])
    verify_binding(case, path)
    result = replay.read(path / "validation.json")
    assert result["passed"] and result["same"] == 128
    print(case, "long TPOT (ms)", (times[-1] - times[0]) / (len(times) - 1) / 1e6,
          "C64 output tokens/s", result["steady_tps"], flush=True)


def verify_binding(case, path):
    if case == "V":
        actual = replay.read(path / "actual.json")
        assert "tensor_parallel_size=4," in actual["parallel_config"]
        assert "flash_attn_version=3," in actual["attention_config"]
        assert "max_num_seqs=64," in actual["scheduler_config"]
        assert "max_num_batched_tokens=2048," in actual["scheduler_config"]
        return
    engine = replay.read(path / "engine.json")
    if case.startswith("A"):
        assert len(engine["rank_final"]) == len(replay.GPU)
        for rank in engine["rank_final"]:
            stats = rank["worker_preparation"]
            assert stats["mixed_fa2_policy"] == CASES[case]["mixed_fa2_policy"]
            if case == "A-auto":
                assert stats["mixed_fa2_overrides"] == 0
    else:
        assert len(engine["rank_startup"]) == len(replay.GPU)
        for rank in engine["rank_startup"]:
            binding = rank["stages"]["operator_backend"]
            assert (binding["fa3_decode_schedule"], binding["fa3_decode_splits"]) == decode_settings(case)
            assert binding.get("fa3_query_view", False) == CASES[case].get("fa3_query_view", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("phase", choices=("prepare", "save", "check", "short", "prefix64", "run"), nargs="?", default="prepare")
    parser.add_argument("--drain", action="store_true", help="Append two short historical tail probes to check")
    parser.add_argument("--recheck", action="store_true", help="Keep a separate prefix64 run after a timing anomaly")
    args = parser.parse_args()
    if args.drain and args.phase != "check":
        parser.error("--drain is only for check")
    if args.recheck and (args.phase != "prefix64" or not args.case.startswith("B-")):
        parser.error("--recheck requires a B prefix64 run")
    if not __debug__:
        parser.error("validation requires Python assertions")
    g, tag = bind(args.case)
    archive = replay.OUT / (g + "-archive")
    if args.phase == "prepare":
        if g == "V":
            python, _, spec = replay.config(g, "check", None)
            assert "max_model_len" not in spec["kwargs"]
            print(args.case, python, spec["kwargs"])
            return
        from ember.distributed.config import ParallelConfig

        _, _, spec = replay.config(g, "check" if g == "A" else "save", archive)
        config = ParallelConfig(**spec["config"])
        for key, value in CASES[args.case].items():
            assert getattr(config, key) == value
        if g == "B":
            assert (config.fa3_decode_schedule, config.fa3_decode_splits) == decode_settings(args.case)
        assert config.max_context == replay.model_default(True)
        print(args.case, CASES[args.case], "archive", archive, "tag", tag)
        return
    if args.phase == "save" and g != "B":
        parser.error("Only B needs a new SAVE")
    if args.phase == "short" and g not in "AB":
        parser.error("The LOAD-only short probe requires an Ember SAVE control")
    if g == "B" and args.phase != "save":
        inspect_archive(args.case, archive)
    check = replay.OUT / (g + "-check" + tag)
    if args.phase in ("prefix64", "run"):
        verify_check(args.case, check)
    if args.recheck:
        tag = "-recheck"
        alias = replay.OUT / "B-check-recheck"
        if not alias.exists():
            alias.symlink_to(check.resolve(strict=True))
        assert alias.samefile(check)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    replay.run(g, args.phase, tag, drain=drain_probes() if args.drain else None)
    if args.phase == "save":
        replay.save(replay.OUT / "B-save" / "decode_graphs.json", inspect_archive(args.case, archive))
    if args.phase == "check":
        verify_check(args.case, check)
    if args.phase in ("short", "prefix64", "run"):
        verify_binding(args.case, replay.OUT / (g + "-" + args.phase + tag))


if __name__ == "__main__":
    main()
