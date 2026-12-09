"""Collect raw comparison-v2 data on h20, using the canonical Ember worktree."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import threading
import time
import traceback
from urllib.request import Request, urlopen

try:
    from experiments import three_way_metrics as old
except ModuleNotFoundError:
    import three_way_metrics as old


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("sglang_native", "sglang_compatible", "sglang_foundry", "ember")
P0 = ("mixed_c16", "long_prefill_c64", "short_decode",
      "shared_prefix_c16_warm", "balanced_c16",
      "shared_prefix_c16_cold", "long_context_c4")
P1 = ("long_decode_c1", "long_decode_c16", "prefix_only_warm_c16")
SIZES = (128, 512, 1024, 2048)


def dump(path, value):
    old.write(Path(path), value)


def load(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def configuration(path):
    cfg = old.config(path)
    if cfg.get("borrowed_gpu_permission"):
        raise ValueError("comparison-v2 requires a current scheduler allocation")
    if Path(cfg["ember_source"]).resolve() != ROOT:
        raise ValueError("ember_source must be the canonical running worktree")
    cfg["output"] = str(Path(cfg["output"]).resolve())
    cfg["native_chunk_size"] = int(cfg.get("native_chunk_size", 2048))
    cfg["native_extra_args"] = list(cfg.get("native_extra_args", ["--enable-mixed-chunk"]))
    cfg["compatible_chunk_size"] = int(cfg.get("compatible_chunk_size", 128))
    cfg["compatible_extra_args"] = list(cfg.get("compatible_extra_args", []))
    return cfg


def prepare(cfg):
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=False)
    old_fixture = load(cfg["historical_fixture"])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    cases = {x["name"]: x for x in old_fixture["cases"]}
    for name, count in (("long_decode_c1", 1), ("long_decode_c16", 16)):
        cases[name] = {"name": name, "cache": "cold", "output_tokens": 512,
                       "prompts": [old.fixture_prompt(tokenizer, f"v2 {name} {i}", 128)
                                   for i in range(count)]}
    shared = tokenizer.decode(cases["shared_prefix_c16_cold"]["prompts"][0]["input_ids"][:1600])
    def prefix_prompts(tag):
        return [old.fixture_prompt(tokenizer, f"v2 prefix {tag} {i}", 2048,
                                   common_text=shared) for i in range(16)]
    warmup = prefix_prompts("warmup")
    measured = prefix_prompts("measured")
    for a, b in zip(warmup, measured):
        if a["input_ids"][:1536] != b["input_ids"][:1536] or a["input_ids"] == b["input_ids"]:
            raise AssertionError("prefix-only fixture boundary is wrong")
    cases["prefix_only_warm_c16"] = {
        "name": "prefix_only_warm_c16", "cache": "prefix_only",
        "output_tokens": 64, "prompts": measured, "warmup_prompts": warmup}
    arrival_prompts = [old.fixture_prompt(tokenizer, f"v2 arrival {i:04d}", SIZES[i % 4])
                       for i in range(1024)]
    fixture = {"model": cfg["model"], "historical_sha256": old_fixture["sha256"],
               "cases": cases, "arrival_prompts": arrival_prompts, "seed": 20261208}
    fixture["sha256"] = digest(fixture)
    dump(root / "fixture.json", fixture)
    dump(root / "config.json", cfg)
    print(json.dumps({"fixture": str(root / "fixture.json"), "sha256": fixture["sha256"]}))


def command(cfg, arm, mode, directory):
    if arm == "ember":
        return [cfg["ember_python"], str(ROOT / "experiments/comparison_v2_server.py"),
                "--model", cfg["model"], "--archive", str(Path(cfg["output"]) / "ember-archive"),
                "--mode", mode, "--output", str(directory), "--port", str(cfg["port"])]
    original_arm = "sglang_foundry" if arm == "sglang_foundry" else "sglang_plain"
    result = old.command(cfg, original_arm, mode, directory)
    if arm == "sglang_native":
        for flag in ("--disable-custom-all-reduce", "--enable-torch-symm-mem",
                     "--enforce-disable-flashinfer-allreduce-fusion"):
            result.remove(flag)
        i = result.index("--chunked-prefill-size")
        result[i + 1] = str(cfg["native_chunk_size"])
        result += cfg["native_extra_args"]
    else:
        i = result.index("--chunked-prefill-size")
        result[i + 1] = str(cfg["compatible_chunk_size"])
        result += cfg["compatible_extra_args"]
    return result


def arm_env(cfg, arm):
    env = old.environment(cfg, "ember" if arm == "ember" else
                          "sglang_foundry" if arm == "sglang_foundry" else "sglang_plain")
    if arm != "ember":
        env["PYTHONPATH"] = str(ROOT / "experiments/comparison_v2_hook") + ":" + env["PYTHONPATH"]
        env["COMPARISON_V2_TRACE"] = "1"
    return env


def stream_request(url, arm, prompt, count, request_id, *, planned_ns=None,
                   barrier=None, timeout=360):
    if barrier is not None:
        barrier.wait(timeout=60)
    sent_ns = time.monotonic_ns()
    body = ({"prompt": prompt["text"], "max_new_tokens": count} if arm == "ember" else
            {"text": prompt["text"], "sampling_params": {
                "temperature": 0, "max_new_tokens": count, "ignore_eos": True}, "stream": True})
    req = Request(url + ("/generate_stream" if arm == "ember" else "/generate"),
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json",
                           "X-Comparison-Request-ID": request_id})
    row = {"request_id": request_id, "planned_ns": planned_ns, "sent_ns": sent_ns,
           "input_tokens": len(prompt["input_ids"]), "target_output_tokens": count,
           "events": [], "tokens": [], "done": False, "error": None}
    try:
        with urlopen(req, timeout=timeout) as response:
            row["http_status"] = response.status
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                now = time.monotonic_ns()
                data = line[6:].strip()
                if data == b"[DONE]":
                    row["done"] = True
                    row["done_ns"] = now
                    break
                item = json.loads(data)
                if "error" in item:
                    raise RuntimeError(str(item["error"]))
                current = item["output_ids"]
                if current[:len(row["tokens"])] != row["tokens"]:
                    raise AssertionError("SSE token sequence is not cumulative")
                added = current[len(row["tokens"]):]
                row["events"].append({"tc_ns": now, "added_ids": added,
                                      "cumulative_count": len(current)})
                row["tokens"] = current
                row["server_metadata"] = item.get("meta_info", row.get("server_metadata", {}))
        if not row["done"] or len(row["tokens"]) != count:
            raise AssertionError(f'incomplete stream {len(row["tokens"])} / {count}')
        reported = row.get("server_metadata", {}).get("prompt_tokens")
        if reported is not None and prompt["input_ids"] and reported != len(prompt["input_ids"]):
            raise AssertionError(f"prompt token count {reported} differs")
    except Exception:
        row["error"] = traceback.format_exc()
    row["finished_ns"] = time.monotonic_ns()
    return row


def sample_memory(gpus, stop, samples):
    while not stop.is_set():
        samples.append({"time_ns": time.monotonic_ns(), "mib": old.gpu_memory(gpus)})
        stop.wait(0.25)


def synchronous_wave(url, arm, case, gpus, tag):
    prompts = case["prompts"]
    barrier = threading.Barrier(len(prompts) + 1)
    stop = threading.Event()
    samples = []
    monitor = threading.Thread(target=sample_memory, args=(gpus, stop, samples), daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futures = [pool.submit(stream_request, url, arm, prompt, case["output_tokens"],
                                   f"{tag}-{i:03d}", barrier=barrier)
                       for i, prompt in enumerate(prompts)]
            barrier.wait(timeout=60)
            rows = [future.result() for future in futures]
    finally:
        stop.set()
        monitor.join()
    return {"requests": rows, "memory_samples": samples,
            "all_complete": all(not r["error"] for r in rows),
            "peak_memory_mib": {str(g): max(s["mib"][g] for s in samples) for g in gpus}}


def arrival_trace(rate, duration, seed, prompt_count):
    rng = random.Random(seed)
    events = []
    t = 0.0
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            break
        events.append({"offset_ns": round(t * 1e9), "prompt_index": len(events) % prompt_count,
                       "phase": "warmup" if t < 30 else "measurement"})
    return {"rate_per_second": rate, "duration_seconds": duration, "seed": seed,
            "events": events}


def arrival_wave(url, arm, fixture, trace, gpus, tag):
    stop = threading.Event()
    samples = []
    monitor = threading.Thread(target=sample_memory, args=(gpus, stop, samples), daemon=True)
    monitor.start()
    rows = {}
    lock = threading.Lock()
    threads = []
    anchor = time.monotonic_ns()
    def send(event, index):
        row = stream_request(url, arm, fixture["arrival_prompts"][event["prompt_index"]],
                             128, f"{tag}-{index:04d}",
                             planned_ns=anchor + event["offset_ns"], timeout=270)
        row["phase"] = event["phase"]
        with lock:
            rows[index] = row
    try:
        for i, event in enumerate(trace["events"]):
            deadline = anchor + event["offset_ns"]
            remaining = (deadline - time.monotonic_ns()) / 1e9
            if remaining > 0:
                time.sleep(remaining)
            thread = threading.Thread(target=send, args=(event, i), daemon=True)
            thread.start()
            threads.append(thread)
        drain_deadline = anchor + round((trace["duration_seconds"] + 120) * 1e9)
        for thread in threads:
            remaining = (drain_deadline - time.monotonic_ns()) / 1e9
            if remaining > 0:
                thread.join(remaining)
    finally:
        stop.set()
        monitor.join()
    pending = [i for i, thread in enumerate(threads) if thread.is_alive()]
    return {"anchor_ns": anchor, "trace_sha256": digest(trace),
            "requests": [rows.get(i, {"request_id": f"{tag}-{i:04d}",
                                      "phase": trace["events"][i]["phase"],
                                      "planned_ns": anchor + trace["events"][i]["offset_ns"],
                                      "error": "not completed before drain deadline"})
                         for i in range(len(threads))],
            "pending_indices": pending, "memory_samples": samples,
            "peak_memory_mib": {str(g): max(s["mib"][g] for s in samples) for g in gpus}}


def git_identity():
    return {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "diff_sha256": hashlib.sha256(subprocess.check_output(
                ["git", "diff", "--binary", "HEAD"], cwd=ROOT)).hexdigest(),
            "runner_sha256": old.file_sha256(ROOT / "experiments/comparison_v2.py"),
            "server_sha256": old.file_sha256(ROOT / "experiments/comparison_v2_server.py"),
            "sglang_hook_sha256": old.file_sha256(
                ROOT / "experiments/comparison_v2_hook/sitecustomize.py")}


def run_unit(cfg, arm, mode, name, case=None, fixture=None, trace=None):
    root = Path(cfg["output"])
    directory = root / "runs" / name
    directory.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", cfg["port"]))
    cmd = command(cfg, arm, mode, directory)
    env = arm_env(cfg, arm)
    dump(directory / "command.json", {"argv": cmd, "cwd": str(ROOT if arm == "ember" else
         Path(cfg["sglang_source"])), "pythonpath": env["PYTHONPATH"], "git": git_identity()})
    url = f"http://127.0.0.1:{cfg['port']}"
    row = {"name": name, "arm": arm, "mode": mode, "passed": False}
    process = None
    start = time.monotonic_ns()
    try:
        with (directory / "server.log").open("w") as log:
            process = subprocess.Popen(cmd, cwd=ROOT if arm == "ember" else cfg["sglang_source"],
                                       env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            old.wait_ready(process, url, "ember" if arm == "ember" else "sglang_plain")
            row["ready_ns"] = time.monotonic_ns()
            row["startup_seconds"] = (row["ready_ns"] - start) / 1e9
            row["ready_memory_mib"] = old.gpu_memory(cfg["gpus"])
            canary = stream_request(url, arm,
                {"text": "Continue the alphabet after A, B, C:", "input_ids": []},
                8, name + "-canary")
            row["canary"] = canary
            row["canary_done_ns"] = time.monotonic_ns()
            if canary["error"]:
                raise RuntimeError("canary failed")
            if arm == "ember" and mode == "load":
                startup = load(directory / "startup.json")
                if not all(r["capture_calls"] == r["cuda_capture_calls"] == 0
                           for r in startup["execution"]["rank_startup"]):
                    raise AssertionError("Ember LOAD performed capture")
            if arm == "sglang_foundry" and mode == "load":
                log.flush()
                if (directory / "server.log").read_text().count("Loaded 7 SGLang graphs") != 4:
                    raise AssertionError("Foundry LOAD graph count differs")
            if case:
                row["canary_memory_mib"] = old.gpu_memory(cfg["gpus"])
                if case["cache"] == "warm":
                    row["warmup"] = synchronous_wave(url, arm, case, cfg["gpus"], name + "-warm")
                elif case["cache"] == "prefix_only":
                    warm = dict(case, prompts=case["warmup_prompts"])
                    row["warmup"] = synchronous_wave(url, arm, warm, cfg["gpus"], name + "-warm")
                if "warmup" in row and not row["warmup"]["all_complete"]:
                    raise RuntimeError("warmup wave failed")
                if trace:
                    row["measurement"] = arrival_wave(url, arm, fixture, trace, cfg["gpus"], name)
                else:
                    row["measurement"] = synchronous_wave(url, arm, case, cfg["gpus"], name)
                row["after_memory_mib"] = old.gpu_memory(cfg["gpus"])
                if arm == "ember":
                    with urlopen(url + "/stats", timeout=10) as response:
                        row["execution_stats"] = json.load(response)
                row["passed"] = all(not r["error"] for r in row["measurement"]["requests"])
            else:
                row["passed"] = True
            with urlopen(url + "/comparison_trace", timeout=30) as response:
                dump(directory / "service-events.json", json.load(response))
    except Exception:
        row["error"] = traceback.format_exc()
    finally:
        if process is not None:
            try:
                old.stop_server(process, cfg["gpus"])
            except Exception:
                row["cleanup_error"] = traceback.format_exc()
                row["passed"] = False
        row["process_wall_seconds"] = (time.monotonic_ns() - start) / 1e9
        if mode == "save":
            archive = root / ("ember-archive" if arm == "ember" else "sglang-archive")
            row["archive_bytes"] = sum(p.stat().st_size for p in archive.rglob("*") if p.is_file())
        dump(directory / "summary.json", row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "preflight", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = configuration(args.config)
    if args.action == "prepare":
        prepare(cfg)
        return
    root = Path(cfg["output"])
    fixture = load(root / "fixture.json")
    if fixture["sha256"] != digest({k: v for k, v in fixture.items() if k != "sha256"}):
        raise AssertionError("fixture digest differs")
    if args.action == "preflight":
        trial_root = Path(cfg["output"] + "-preflight")
        trial_root.mkdir(parents=True, exist_ok=False)
        trial_cfg = dict(cfg, output=str(trial_root),
                         compatible_extra_args=["--enable-mixed-chunk"])
        dump(trial_root / "config.json", trial_cfg)
        (trial_root / "foundry.toml").write_text(
            f'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{trial_root / "sglang-archive"}"\n')
        prompts = fixture["arrival_prompts"]
        cases = [
            {"name": "preflight_mixed", "cache": "cold", "output_tokens": 64,
             "prompts": prompts[:16]},
            {"name": "preflight_c64", "cache": "cold", "output_tokens": 32,
             "prompts": prompts[3:259:4]},
        ]
        created = []
        rows = []
        try:
            state, lease = old.allocation(trial_cfg, created)
            dump(trial_root / "allocation.json", {"status": state, "lease": lease})
            for arm, mode, case in [
                ("sglang_foundry", "save", None),
                ("sglang_native", "native", cases[0]),
                ("sglang_compatible", "native", cases[0]),
                ("sglang_foundry", "load", cases[0]),
                ("sglang_native", "native", cases[1]),
                ("sglang_compatible", "native", cases[1]),
                ("sglang_foundry", "load", cases[1]),
            ]:
                old.allocation(trial_cfg, created)
                name = f'{case["name"] if case else "prepare"}-{arm}'
                row = run_unit(trial_cfg, arm, mode, name, case)
                rows.append({"name": name, "passed": row["passed"]})
                dump(trial_root / "index.json", rows)
                print(json.dumps(rows[-1]), flush=True)
                if not row["passed"]:
                    break
        finally:
            remaining = old.gpu_processes(cfg["gpus"])
            released = []
            if not remaining:
                for claim in created:
                    subprocess.run(["scheduler", "claim", "release", claim], check=True)
                    released.append(claim)
            dump(trial_root / "cleanup.json", {"gpu_processes": remaining,
                "created_claims": created, "released_claims": released,
                "reserves_cancelled": []})
        dump(trial_root / "complete.json", {"all_passed": all(x["passed"] for x in rows),
                                           "units": len(rows)})
        return
    before = old.identity(cfg)
    stock = old.verify_stock(cfg)
    if args.resume:
        if before != load(root / "identity-before.json"):
            raise AssertionError("source identity changed before resume")
        index = load(root / "index.json")
    else:
        if (root / "index.json").exists():
            raise FileExistsError("existing run; use --resume")
        dump(root / "identity-before.json", before)
        dump(root / "stock-before.json", stock)
        dump(root / "git-before.json", git_identity())
        index = []
    created_claims = []
    def execute(arm, mode, name, case=None, trace=None, *, required=False):
        prior = next((x for x in index if x["name"] == name), None)
        if prior and (prior["passed"] or not required):
            return load(root / "runs" / name / "summary.json")
        if prior:
            index.remove(prior)
            source = root / "runs" / name
            destination = root / "runs" / ("failed-" + name)
            if destination.exists():
                raise FileExistsError(destination)
            source.rename(destination)
        old.allocation(cfg, created_claims)
        row = run_unit(cfg, arm, mode, name, case, fixture, trace)
        index.append({"name": row["name"], "passed": row["passed"]})
        dump(root / "index.json", index)
        print(json.dumps(index[-1]), flush=True)
        if required and not row["passed"]:
            raise RuntimeError(f"required qualification failed: {name}")
        return row
    try:
        state, lease = old.allocation(cfg, created_claims)
        dump(root / "allocation.json", {"status": state, "lease": lease})
        if not (root / "foundry.toml").exists():
            (root / "foundry.toml").write_text(
                f'base_addr = 0x600000000000\nregion_size = "256GB"\n'
                f'workspace_root = "{root / "sglang-archive"}"\n')
        for arm in ("sglang_foundry", "ember"):
            execute(arm, "save", "save-" + arm, required=True)
        for arm in ARMS:
            execute(arm, "native" if arm.endswith(("native", "compatible")) else "load",
                    "qualification-" + arm, required=True)
        for i, name in enumerate(P0):
            case = fixture["cases"][name]
            order = ARMS[i % 4:] + ARMS[:i % 4]
            for arm in order:
                execute(arm, "native" if arm.endswith(("native", "compatible")) else "load",
                        f"p0-{name}-{arm}", case)
        for name in P1:
            case = fixture["cases"][name]
            for arm in ("sglang_native", "sglang_foundry", "ember"):
                execute(arm, "native" if arm == "sglang_native" else "load",
                        f"p1-{name}-{arm}", case)
        native_mixed = load(root / "runs/p0-mixed_c16-sglang_native/summary.json")
        native_rows = native_mixed["measurement"]["requests"]
        first = min(r["sent_ns"] for r in native_rows)
        last = max(r["finished_ns"] for r in native_rows)
        reference_rate = sum(len(r["tokens"]) for r in native_rows) / ((last - first) / 1e9) / 128
        dump(root / "arrival-reference.json", {"lambda_ref": reference_rate,
                                                 "source": "p0-mixed_c16-sglang_native"})
        for level, factor in (("low", .5), ("medium", .8), ("high", 1.1)):
            trace = arrival_trace(reference_rate * factor, 150, 20261208, len(fixture["arrival_prompts"]))
            dump(root / f"arrival-{level}.json", trace)
            case = {"name": "arrival_" + level, "cache": "cold", "output_tokens": 128,
                    "prompts": []}
            for arm in ("sglang_native", "sglang_foundry", "ember"):
                execute(arm, "native" if arm == "sglang_native" else "load",
                        f"p2-{level}-{arm}", case, trace)
    finally:
        dump(root / "identity-after.json", old.identity(cfg))
        dump(root / "stock-after.json", old.verify_stock(cfg))
        dump(root / "git-after.json", git_identity())
        remaining = old.gpu_processes(cfg["gpus"])
        released = []
        if not remaining:
            for claim in created_claims:
                subprocess.run(["scheduler", "claim", "release", claim], check=True)
                released.append(claim)
        dump(root / "cleanup.json", {"gpu_processes": remaining, "created_claims": created_claims,
                                     "released_claims": released, "reserves_cancelled": []})
    dump(root / "run-complete.json", {"units": len(index),
                                     "all_passed": all(x["passed"] for x in index)})


if __name__ == "__main__":
    main()
