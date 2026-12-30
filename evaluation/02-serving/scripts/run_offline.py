"""Run individual offline trace cells on an allocated h20 group. Use the seeded Python in the repository root."""

import csv
import hashlib
import json
import os
import signal
import socket
import subprocess as sp
import sys
import time
from datetime import datetime
from pathlib import Path

from benchmarks.memory import MemorySampler

from model_default import CONFIG, ENGINE, ROOT, check_context, model_default

SCRIPTS = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUNS = REPO / "experiments/runs"
BASE = RUNS / "evaluation-serving-20261229"
TRACE = os.environ.get("OFFLINE_TRACE", "azure")
if TRACE not in CONFIG["offline"]["sample_sizes"]:
    raise ValueError(TRACE)
OUT = BASE / TRACE
EE = RUNS / "evaluation-e2e-20261229"
OPS = RUNS / "vllm-ops-20261229"
PAPER = ROOT / CONFIG["offline"]["directory"]
MODEL = Path(ENGINE["model_dir"])
GPU = os.environ.get("OFFLINE_GPU_IDS", os.environ.get("AZURE_GPU_IDS", "0,1,2,3")).split(",")
if len(GPU) != 4 or len(set(GPU)) != 4 or not all(x.isdecimal() for x in GPU):
    raise ValueError(f"Expected four distinct physical GPUs, got {GPU}")
clock = time.perf_counter_ns


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    p.write_text(json.dumps(obj, default=str) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    import numpy as np

    from workloads import input_ids

    cap = model_default(True)
    OUT.mkdir(exist_ok=True)
    sp.run(["sha256sum", "-c", "SHA256SUMS"], cwd=PAPER, check=True)
    jobs = []
    with (OUT / f"{TRACE}.u32").open("xb") as f, (PAPER / f"{TRACE}.csv").open() as src:
        for i, r in enumerate(csv.DictReader(src), 1):
            x, y = int(r["input_tokens"]), int(r["output_tokens"])
            assert int(r["request"]) == i and x + y <= cap and x > 0 and y > 0
            hashes = json.loads(r["hash_ids"]) if r["hash_ids"] else None
            ids = np.asarray(input_ids(r["trace"], int(r["row"]), x, hashes), dtype="<u4").tobytes()
            assert hashlib.sha256(ids).hexdigest() == r["input_sha256"]
            jobs.append([i, f.tell() // 4, x, y])
            f.write(ids)
    assert len(jobs) == CONFIG["offline"]["sample_sizes"][TRACE]
    save(
        OUT / "input.json", dict(jobs=jobs, packed=sha(OUT / f"{TRACE}.u32"), manifest=sha(PAPER / f"{TRACE}.csv"))
    )
    print(len(jobs), sum(x[2] for x in jobs), sum(x[3] for x in jobs))
    if TRACE != "azure":
        # Keep the validated archives and independent SAVE controls for all traces.
        for g in "ABC":
            source = archive_dir(g).parent / (g + "-save")
            (OUT / (g + "-save")).symlink_to(source.resolve(strict=True), target_is_directory=True)
        (OUT / "foundry.toml").symlink_to((BASE / "azure/foundry.toml").resolve(strict=True))
        return
    toml = (EE / "foundry.toml").read_text().split("workspace_root")[0]
    (OUT / "foundry.toml").write_text(
        toml + 'workspace_root = "' + str((OUT / "C-archive").resolve()) + '"\n'
    )


def lease(f, reservation_id=None, deadline=None):
    for _ in range(6):
        s = json.loads(sp.check_output(["scheduler", "status", "--gpus", *GPU]))
        if s["monitor"]["fresh"] and not any(s["monitor"]["processes"].values()):
            break
        time.sleep(2)
    else:
        raise RuntimeError("GPU monitor not fresh or GPUs occupied")
    now = stop = time.time()

    def seconds(t):
        return datetime.fromisoformat(t).timestamp()

    claim = os.environ.get("AZURE_CLAIM_ID") if reservation_id is None else None
    for a in sorted(s["my_allocations"], key=lambda x: x["start"]):
        if (
            a["kind"] == ("claim" if claim else "reservation")
            and (not claim or a["id"] == claim)
            and a["state"] == "active"
            and a["uid"] == s["uid"]
            and (reservation_id is None or a["id"] == reservation_id)
            and set(GPU) <= set(a["active_gpu_ids"])
            and seconds(a["start"]) <= now
        ):
            stop = max(stop, seconds(a["end"]))
    save(f / "lease.json", s)
    if deadline is not None:
        stop = min(stop, deadline)
    if stop - time.time() < 100:
        raise RuntimeError("No active four-card allocation with remaining time")
    return stop - 45


def identity(f, stage, archive):
    env = dict(os.environ)
    env.update(read(EE / "Asl/command.json")["env"])
    env.update(RUNS=str(RUNS), R=str(OPS), EE=str(EE), MODEL=str(MODEL), CUDA_VISIBLE_DEVICES=",".join(GPU))
    sp.run(["bash", str(EE / "extended.sh"), str(f), stage], env=env, check=True)
    with (f / ("identity." + stage)).open("ab") as ident:
        sp.run(
            [
                "sha256sum",
                *sorted(SCRIPTS.glob("*.py")),
                ROOT / "config/serving.json",
                PAPER / f"{TRACE}.csv",
                MODEL / "config.json",
                MODEL / "tokenizer.json",
                OUT / "foundry.toml",
            ],
            stdout=ident,
            check=True,
        )
        if archive:
            sp.run(
                [
                    "bash",
                    "-o",
                    "pipefail",
                    "-c",
                    'find "$1" -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum',
                    "bash",
                    str(archive),
                ],
                stdout=ident,
                check=True,
            )


def archive_dir(g):
    if TRACE == "azure":
        return OUT / (g + "-archive")
    if g == "C":
        return BASE / "azure/C-archive"
    record = read(ROOT / CONFIG["offline"]["azure_evidence"])[g]
    return Path(record["spec"]["config"]["archive"])


def config(g, phase, archive):
    ref = BASE / "c64" / g
    old = read(ref / "command.json")
    env = old["env"]
    env["CUDA_VISIBLE_DEVICES"] = ",".join(GPU)
    cap = model_default(True)
    spec = dict(group=g, phase=phase, expected=cap, fixture=str(ROOT / CONFIG["synthetic"]["inputs"]))
    if TRACE != "azure":
        if phase not in {"check", "run"}:
            raise ValueError("Reuse the recorded LOAD configuration with check or run")
        record = read(ROOT / CONFIG["offline"]["azure_evidence"])[g]
        field = "config" if g in "AB" else "kwargs" if g == "V" else "args"
        spec[field] = record["spec"][field]
        if g in "AB":
            check_context(g, read(archive / "complete.json")["identity"]["configuration"]["max_context"])
        elif g in "SC":
            args = spec["args"]
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                args[args.index("--port") + 1] = str(sock.getsockname()[1])
        command = record["command"]
        env = dict(command["env"], CUDA_VISIBLE_DEVICES=",".join(GPU))
        return command["argv"][3], env, spec
    if g in "AB":
        cfg = read(ref / "config.json")
        cfg.update(
            archive=str(archive),
            max_context=cap,
            region_size="256GB",
            operator_backend="ember" if g == "A" else "vllm",
            score_graph=True,
        )
        if phase == "save":
            cfg.update(mode="save", load_device_memory_budget_mib=0)
            for key in (
                "NATIVE_LOAD",
                "WEIGHT_ON_STORAGE",
                "EARLY_MODEL_META",
                "WEIGHT_TRANSFER_OVERLAP",
                "SAVED_PREFILL_PLANS",
                "DECODE_LIVE_KV",
            ):
                env.pop("EMBER_" + key, None)
            for key in ("WEIGHT_INDEX", "PREFILL_AOT", "RESIDENT_WEIGHTS"):
                env["EMBER_" + key] = "1"
            if g == "A":
                env["EMBER_FLASHINFER_AOT"] = "1"
        else:
            saved = read(archive / "complete.json")["identity"]["configuration"]
            check_context(g, saved["max_context"])
            assert saved.get("operator_backend", "ember") == cfg["operator_backend"]
        spec["config"] = cfg
    elif g == "V":
        kw = read(ref / "spec.json")["kwargs"]
        kw.pop("max_model_len")
        spec["kwargs"] = kw
    else:
        args = read(ref / "spec.json")["args"]
        i = args.index("--context-length")
        del args[i : i + 2]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            args[args.index("--port") + 1] = str(sock.getsockname()[1])
        if g == "C":
            args[args.index("--cuda-graph-persistence-config") + 1] = str(OUT / "foundry.toml")
            if phase == "save":
                args[args.index("--cuda-graph-persistence") + 1] = "save"
        spec["args"] = args
    return old["argv"][0], env, spec


def exit_group(p):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        time.sleep(1)
    p.wait(timeout=5)


def run(g, phase, tag, *, reservation_id=None, deadline=None, drain=None):
    assert g in list("ABVSC") and (phase in {"save", "check", "prefix64", "run"} or
                                   (phase == "short" and g in "AB"))
    archive = archive_dir(g) if g in "ABC" else None
    if phase == "save":
        assert archive and not archive.exists()
    if phase in ("prefix64", "run"):
        assert read(OUT / (g + "-check" + tag) / "validation.json")["passed"]
    python, extra, spec = config(g, phase, archive)
    if drain is not None:
        assert g in "ABV" and phase == "check"
        spec["drain"] = drain
    inputs = read(OUT / "input.json")
    assert inputs["packed"] == sha(OUT / f"{TRACE}.u32") and inputs["manifest"] == sha(PAPER / f"{TRACE}.csv")
    if phase == "prefix64":
        inputs["jobs"] = inputs["jobs"][:64]
        assert [j[0] for j in inputs["jobs"]] == list(range(1, 65))
    f = OUT / (g + "-" + phase + tag)
    f.mkdir()
    cpus = "90-179" if set(GPU) == {"4", "5", "6", "7"} else "0-89"
    cmd = ["taskset", "-c", cpus, python, str(SCRIPTS / "offline_worker.py"), str(f)]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "EMBER_", "CUDA_", "SGLANG_", "VLLM_", "FOUNDRY_", "LD_"))
    }
    env.update(extra)
    save(f / "command.json", dict(argv=cmd, env=extra))
    identity(f, "before", archive if phase != "save" else None)
    (f / "fincore").write_bytes(
        sp.check_output(["fincore", "-bnr", "-o", "RES,SIZE,FILE", *sorted(MODEL.glob("*.safetensors"))])
    )
    stop = lease(f, reservation_id, deadline)
    if phase == "run" and stop - time.time() < 1200:
        raise RuntimeError("Less than 20 minutes left")
    sampler = MemorySampler(list(map(int, GPU)))
    assert not any(x["compute_pids"] for x in sampler.sample()["devices"].values())
    print(f.name, time.ctime(), "seconds available", int(stop - time.time()), flush=True)
    with (OUT / f"{TRACE}.u32").open("rb") as fd, (f / "server.log").open("w") as log:
        spec.update(fd=fd.fileno(), jobs=inputs["jobs"], manifest=inputs["manifest"])
        save(f / "spec.json", spec)
        sampler.start()
        try:
            start = clock()
            p = sp.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True, pass_fds=[fd.fileno()])
            try:
                save(f / "clock.json", dict(start=start, pid=p.pid, deadline=stop))
                p.wait(timeout=min(stop - time.time(), 900 if phase != "run" else 7200))
            finally:
                if p.poll() is None or p.returncode:
                    exit_group(p)
        finally:
            sampler.stop(f / "memory.jsonl")
    identity(f, "after", archive if phase != "save" else None)
    if p.returncode:
        raise RuntimeError((f / "server.log").read_text()[-1200:])
    assert (f / "identity.before").read_bytes() == (f / "identity.after").read_bytes()
    assert not sampler.errors
    validate(f, sampler.rows)


def validate(f, samples):
    spec = read(f / "spec.json")
    g, phase = spec["group"], spec["phase"]
    start = read(f / "clock.json")["start"]
    marks = read(f / "marks.json")
    check_context(g, marks["context"])
    rows = read(f / "events.json")
    active = [r for r in samples if marks["ready"] <= r["perf_ns"] <= marks["end"]]
    peak = {k: max(r["devices"][k]["used_bytes"] for r in active) / 2**20 for k in GPU}
    result = dict(
        peak=peak,
        ready_s=(marks["ready"] - start) / 1e9,
        elapsed_s=(marks["end"] - start) / 1e9,
        requests=len(rows),
    )
    passed = max(peak.values()) <= CONFIG["environment"]["device_limit_mib"]
    if phase == "short":
        reference, = read(OUT / (g + "-save") / "events.json")
        probe, = rows
        assert spec["config"]["mode"] == "load" and len(probe["times"]) == 16
        result["tpot_ms"] = (probe["times"][-1] - probe["times"][0]) / 15e6
        result["save_load_match"] = probe["ids"] == reference["ids"] and probe["text"] == reference["text"]
        passed &= result["save_load_match"]
    if phase == "check":
        ref = read(REPO / CONFIG["synthetic"]["measurement"]["reference_tokens"])
        test = sorted((r for r in rows if r["request"] > 0), key=lambda r: r["request"])
        by_hash = {r["prompt_sha256"]: r["token_ids"] for r in ref}
        prompts = read(Path(spec["fixture"]))[5:]
        same = sum(
            r["ids"] == by_hash[hashlib.sha256(p.encode()).hexdigest()]
            for r, p in zip(test, prompts, strict=True)
        )
        ticks = sorted(t for r in test for t in r["times"])
        result.update(same=same, steady_tps=65536e9 / (ticks[98303] - ticks[32767]))
        passed &= same == 128
        if g in "ABC":
            ref_ids = read(OUT / (g + "-save") / "events.json")[0]["ids"]
            result["save_load_match"] = ref_ids == rows[0]["ids"]
            passed &= result["save_load_match"]
    if phase in ("prefix64", "run"):
        assert sorted((r["request"], len(r["ids"])) for r in rows) == [(j[0], j[-1]) for j in spec["jobs"]]
        result["output_tps"] = sum(len(r["ids"]) for r in rows) / result["elapsed_s"]
    result["passed"] = passed
    save(f / "validation.json", result)
    print(f.name, result, flush=True)
    if not passed:
        raise RuntimeError("Review validation evidence")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(143))
    if sys.argv[1] == "prepare":
        prepare()
    else:
        for op in sys.argv[1:]:
            g, phase, *tag = op.split(":")
            run(g, phase, tag[0] if tag else "")
