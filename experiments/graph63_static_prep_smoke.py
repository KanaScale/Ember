"""Run a bounded graph 63 static-preparation smoke on the reserved h20 GPUs.

This is a same-host correctness and startup exploration, not a graph benefit test.
The trace arm records archive opens for audit; only untraced arms are timed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from run_sglang_custom_ar_screen import (
    allocation, assert_port_free, stop_server, wait_gpus_empty, wait_ready,
)


COMMIT = "b8eab207d843333be3a5a6739678dd59fe47e89a"
QUALIFIED_SO_SHA = "49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310"
APPROVED_MANIFEST_SHA = "1e731399747ece5cbc2499b9afb4746635b897def2c503cae0adbbf0ecceca2b"
APPROVED_PATCH_SHA = "96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8"
APPROVED_ROOTS_SHA = "ed65a65f6a1afb8ca32c56185c4448cd58ab6e0f359169322cc3c28d59d62df6"
APPROVED_ROOT_COUNT = 109
QUALIFIED_FOUNDRY_ROOT = Path(
    "/home/kanascale/ember-baselines/builds/foundry-operator-runtime-20261130b/python/foundry"
)
STATIC_FLAG = "EMBER_GRAPH63_STATIC_PREP_SMOKE"
PROMPT = ("Continue this ordered list of colors: red, orange, yellow, green, "
          "blue, indigo, violet. Next colors:")
REQUIRED_SGLANG = {
    "srt/model_executor/model_runner.py",
    "srt/model_executor/model_runner_components/cuda_graph_setup.py",
    "srt/model_executor/runner/decode_cuda_graph_runner.py",
    "srt/model_executor/runner/eager_runner.py",
    "srt/layers/attention/flashinfer_backend.py",
    "srt/distributed/device_communicators/custom_all_reduce_v2.py",
    "srt/distributed/device_communicators/symm_workspace.py",
}
APPROVED_DIRTY = {
    "python/sglang/srt/model_executor/model_runner.py",
    "python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py",
    "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
}
REQUIRED_FOUNDRY = {
    "graph.py", "integration/sglang/hooks.py",
    "integration/sglang/pins.py", "integration/sglang/graph_ops.py",
    "integration/sglang/archive_check.py", "libcuda_hook.so",
}
OPENAT_RE = re.compile(
    r'\bopenat2?\([^,]+,\s*(?P<literal>"(?:\\.|[^"\\])*")'
)
OPEN_DIRECT_RE = re.compile(r'\bopen\(\s*(?P<literal>"(?:\\.|[^"\\])*")')
PID_RE = re.compile(r'^\s*(?:\[pid\s+(?P<bracket>\d+)\]|(?P<plain>\d+))\s+')
FD_PATH_RE = re.compile(r'\s=\s\d+<(?P<path>.*)>')
ARCHIVE_NAME_RE = re.compile(
    r'(?:\.cugraph|\.ert|\.erb|\.ets|graph_[^/]*\.json|(?:ember|manifest)\.json)$'
)
GLOBAL_NODE_ARCHIVE_RE = re.compile(r'(?:\.cugraph|\.ert|\.erb|graph_[^/]*\.json)$')


class TraceInconclusive(RuntimeError):
    """The syscall trace cannot support an archive-access conclusion."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def launch_package_roots(server_cwd: Path) -> dict[str, Path]:
    """Resolve imports in the same Python/cwd/env as the eventual server."""
    probe = (
        "import importlib.util,json,pathlib; "
        "names=('sglang','foundry'); "
        "specs={name:importlib.util.find_spec(name) for name in names}; "
        "print(json.dumps({name:str(pathlib.Path(spec.origin).resolve().parent) "
        "if spec and spec.origin and spec.submodule_search_locations else None "
        "for name,spec in specs.items()}))"
    )
    output = subprocess.check_output(
        [sys.executable, "-c", probe], cwd=server_cwd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        text=True, stderr=subprocess.PIPE, timeout=30,
    )
    roots = json.loads(output)
    if not all(roots.get(name) for name in ("sglang", "foundry")):
        raise ValueError("server launch context cannot resolve SGLang and Foundry")
    return {name: Path(value) for name, value in roots.items()}


def source_preflight(manifest_path: Path, server_cwd: Path) -> dict:
    """Inspect selected files without importing SGLang or Foundry CUDA modules."""
    manifest_sha = sha256(manifest_path)
    if manifest_sha != APPROVED_MANIFEST_SHA:
        raise ValueError(f"unapproved source manifest SHA256: {manifest_sha}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "ember-graph63-static-smoke-v1":
        raise ValueError("wrong source manifest kind")
    if manifest.get("sglang_commit") != COMMIT:
        raise ValueError("SGLang commit is not the qualified base")
    patch_path = manifest_path.parent / "startup-optin.patch"
    if manifest.get("patch_sha256") != APPROVED_PATCH_SHA or sha256(patch_path) != APPROVED_PATCH_SHA:
        raise ValueError("approved startup opt-in patch hash mismatch")
    roots = launch_package_roots(server_cwd)
    sglang = roots["sglang"]
    foundry = roots["foundry"]
    if foundry != QUALIFIED_FOUNDRY_ROOT:
        raise ValueError(f"qualified Foundry import root required: {QUALIFIED_FOUNDRY_ROOT}")
    if str(sglang) != manifest.get("sglang_root") or str(foundry) != manifest.get("foundry_root"):
        raise ValueError("import roots differ from the approved overlay manifest")
    pythonpath = os.environ.get("PYTHONPATH", "")
    prefix = [str(sglang.parent), str(foundry.parent)]
    entries = pythonpath.split(os.pathsep)
    if entries[:2] != prefix or manifest.get("pythonpath_prefix") != prefix:
        raise ValueError(f"PYTHONPATH must start with {prefix}")
    actual_commit = subprocess.check_output(
        ["git", "-C", str(sglang), "rev-parse", "HEAD"], text=True,
        stderr=subprocess.PIPE, timeout=20).strip()
    if actual_commit != COMMIT:
        raise ValueError(f"wrong SGLang base commit: {actual_commit}")
    worktree = Path(subprocess.check_output(
        ["git", "-C", str(sglang), "rev-parse", "--show-toplevel"],
        text=True, stderr=subprocess.PIPE, timeout=20).strip()).resolve()
    if worktree != sglang.parents[1]:
        raise ValueError("SGLang import is outside the isolated worktree layout")
    dirty_lines = subprocess.check_output(
        ["git", "-C", str(worktree), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True, stderr=subprocess.PIPE, timeout=30).splitlines()
    dirty = {line[3:].replace("\\", "/") for line in dirty_lines}
    if dirty != APPROVED_DIRTY or any(line[:2] != " M" for line in dirty_lines):
        raise ValueError(f"isolated SGLang dirty paths differ from approved patch: {dirty_lines}")
    sgl_files = manifest.get("sglang_files")
    foundry_files = manifest.get("foundry_files")
    if not isinstance(sgl_files, dict) or not REQUIRED_SGLANG <= sgl_files.keys():
        raise ValueError("source manifest lacks required SGLang file hashes")
    so_files = [name for name in foundry_files or {} if re.fullmatch(r"ops.*\.so", name)]
    if (not isinstance(foundry_files, dict) or len(so_files) != 1
            or not REQUIRED_FOUNDRY <= foundry_files.keys()):
        raise ValueError("source manifest lacks Foundry overlay files or qualified so")
    if foundry_files[so_files[0]] != QUALIFIED_SO_SHA:
        raise ValueError("Foundry so is not the qualified v2 build")
    actual = {"sglang_files": {}, "foundry_files": {}}
    for key, root, expected in (("sglang_files", sglang, sgl_files),
                                ("foundry_files", foundry, foundry_files)):
        for name, digest in expected.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"invalid manifest entry: {name}")
            value = sha256(root / relative)
            actual[key][name] = value
            if value != digest:
                raise ValueError(f"source hash mismatch: {key}/{name}")
    versions = {}
    for package in ("sglang", "foundry-core", "torch", "flashinfer-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {
        "manifest_sha256": manifest_sha, "patch_sha256": sha256(patch_path),
        "sglang_dirty_status": dirty_lines, "sglang_root": str(sglang),
        "foundry_root": str(foundry), "sglang_commit": actual_commit,
        "python": sys.executable, "server_cwd": str(server_cwd.resolve()),
        "pythonpath": pythonpath,
        "pythonpath_prefix": prefix, "package_versions": versions, **actual,
    }


def remaining_seconds(lease: dict) -> float:
    return (datetime.fromisoformat(lease["end"]) -
            datetime.now(datetime.fromisoformat(lease["end"]).tzinfo)).total_seconds()


def request_once(url: str, max_tokens: int, hard_timeout: int) -> dict:
    body = json.dumps({
        "text": PROMPT,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_tokens,
                            "ignore_eos": True},
        "stream": True,
    }).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    start = time.monotonic_ns()
    deadline = start + hard_timeout * 1_000_000_000
    first = None
    ids: list[int] = []
    event_lines: list[str] = []
    server_e2e = None
    done = False
    with urlopen(request, timeout=min(30, hard_timeout)) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected a streamed response")
        for raw in response:
            if time.monotonic_ns() >= deadline:
                raise TimeoutError("request exceeded monotonic hard deadline")
            line = raw.decode("utf-8").rstrip("\r\n")
            if line:
                event_lines.append(line)
                continue
            data = "\n".join(part[5:].strip() for part in event_lines
                             if part.startswith("data:"))
            event_lines.clear()
            if data == "[DONE]":
                done = True
                break
            if not data:
                continue
            payload = json.loads(data)
            if "error" in payload:
                raise RuntimeError(payload["error"])
            current = payload["output_ids"]
            if (not isinstance(current, list) or len(current) < len(ids)
                    or current[:len(ids)] != ids):
                raise ValueError("noncumulative output_ids")
            if first is None and current:
                first = time.monotonic_ns()
            ids = current
            latency = payload.get("meta_info", {}).get("e2e_latency")
            if isinstance(latency, (int, float)):
                server_e2e = float(latency)
    end = time.monotonic_ns()
    if end >= deadline:
        raise TimeoutError("request exceeded monotonic hard deadline")
    if not done or first is None or len(ids) != max_tokens:
        raise ValueError(f"incomplete output: done={done}, tokens={len(ids)}")
    return {
        "output_ids": ids, "request_start_monotonic_ns": start,
        "first_token_arrival_monotonic_ns": first,
        "request_complete_monotonic_ns": end,
        "first_token_arrival_seconds": (first - start) / 1e9,
        "completion_seconds": (end - start) / 1e9,
        "server_e2e_seconds": server_e2e,
        "measurement": "same-host loopback SSE arrival; not internal kernel timing",
    }


def bounded_request_once(url: str, max_tokens: int, hard_timeout: int) -> dict:
    """Bound the entire blocking SSE request with a monotonic thread join."""
    outcome: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            outcome.put((True, request_once(url, max_tokens, hard_timeout)))
        except BaseException as exc:
            outcome.put((False, exc))

    thread = threading.Thread(target=worker, name="graph63-smoke-request", daemon=True)
    deadline = time.monotonic() + hard_timeout
    thread.start()
    thread.join(max(0, deadline - time.monotonic()))
    if thread.is_alive():
        raise TimeoutError("request exceeded monotonic hard deadline")
    ok, value = outcome.get_nowait()
    if not ok:
        raise value
    return value


def markers(log: Path, label: str) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if label not in line:
            continue
        payload = json.loads(line.split(label, 1)[1].strip())
        rank = payload.get("tp_rank")
        if not isinstance(rank, int) or rank in found:
            raise ValueError(f"duplicate or invalid {label} rank")
        found[rank] = payload
    if set(found) != set(range(4)):
        raise ValueError(f"expected {label} for ranks 0..3, observed {sorted(found)}")
    return found


def audit_archive_opens(trace: Path, archive_roots: list[Path]) -> dict:
    """Audit traced opens, resolving symlinks and fd paths; flag ambiguity."""
    roots = [root.resolve() for root in archive_roots]
    hits: list[str] = []
    global_node_hits: list[str] = []
    unresolved: list[str] = []
    failed_archive_attempts: list[str] = []
    failed_relative_archive_like: list[str] = []
    failed_unrelated_probes = 0
    pids: set[int] = set()
    line_count = 0
    open_count = 0
    with trace.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line_count += 1
            pid = PID_RE.match(line)
            if pid:
                pids.add(int(pid.group("bracket") or pid.group("plain")))
            if not any(call in line for call in ("open(", "openat(", "openat2(")):
                continue
            open_count += 1
            parsed = OPENAT_RE.search(line) or OPEN_DIRECT_RE.search(line)
            if (not parsed or " <unfinished ...>" in line or "<... open" in line
                    or "\ufffd" in line):
                unresolved.append(line.rstrip())
                continue
            try:
                opened = ast.literal_eval(parsed.group("literal"))
            except (SyntaxError, ValueError):
                unresolved.append(line.rstrip())
                continue
            if not isinstance(opened, str) or not opened or "..." in opened:
                unresolved.append(line.rstrip())
                continue
            opened_path = Path(opened)
            under_archive = (opened_path.is_absolute() and
                             any(opened_path.resolve().is_relative_to(root) for root in roots))
            if re.search(r'\s=\s-1(?:\s|$)', line):
                if under_archive:
                    failed_archive_attempts.append(line.rstrip())
                elif not opened_path.is_absolute() and ARCHIVE_NAME_RE.search(
                        opened.replace("\\", "/")):
                    failed_relative_archive_like.append(line.rstrip())
                else:
                    failed_unrelated_probes += 1
                continue
            fd_match = FD_PATH_RE.search(line)
            candidates = []
            if opened_path.is_absolute():
                candidates.append(opened_path)
            fd_path = Path(fd_match.group("path")) if fd_match else None
            if fd_path is not None and fd_path.is_absolute():
                candidates.append(fd_path)
            successful = bool(re.search(r'\s=\s\d+(?:<|\s|$)', line))
            if (not candidates or (successful and (fd_path is None or not fd_path.is_absolute()))
                    or " (deleted)" in line):
                unresolved.append(line.rstrip())
                continue
            resolved_candidates = [candidate.resolve() for candidate in candidates]
            if under_archive or any(
                    any(candidate.is_relative_to(root) for root in roots)
                    for candidate in resolved_candidates):
                hits.append(line.rstrip())
            if any(GLOBAL_NODE_ARCHIVE_RE.search(str(candidate).replace("\\", "/"))
                   for candidate in candidates):
                global_node_hits.append(line.rstrip())
    return {
        "line_count": line_count, "open_count": open_count,
        "traced_pids": sorted(pids), "archive_open_hit_count": len(hits),
        "archive_open_hits": hits[:20], "unresolved_count": len(unresolved),
        "global_node_archive_hit_count": len(global_node_hits),
        "global_node_archive_hits": global_node_hits[:20],
        "unresolved_examples": unresolved[:20],
        "failed_archive_attempt_count": len(failed_archive_attempts),
        "failed_archive_attempts": failed_archive_attempts[:20],
        "failed_relative_archive_like_count": len(failed_relative_archive_like),
        "failed_relative_archive_like": failed_relative_archive_like[:20],
        "failed_unrelated_probe_count": failed_unrelated_probes,
        "coverage_minimum_met": line_count > 0 and open_count >= 4 and len(pids) >= 4,
    }


def run_arm(args, name: str, traced: bool, base: list[str], env: dict,
            summary: dict, lease_id: str, lease_kind: str, lease_end: str) -> None:
    lease = allocation(lease_id, args.gpus, lease_kind)
    arm_budget = args.startup_timeout + args.request_timeout + 120
    if lease["end"] != lease_end or remaining_seconds(lease) < arm_budget:
        raise TimeoutError("GPU reservation changed or lacks startup, request and cleanup budget")
    assert_port_free(args.port)
    arm_dir = args.output / name
    arm_dir.mkdir()
    static = name.startswith("static")
    command = base[:]
    arm_env = env.copy()
    arm_env[STATIC_FLAG] = "1" if static else "0"
    trace_file = arm_dir / "openat.strace"
    if traced:
        command = ["strace", "-f", "-yy", "-qq", "-e",
                   "trace=open,openat,openat2,chdir,fchdir", "-s", "4096",
                   "-o", str(trace_file), "--", *command]
    record = {"name": name, "traced": traced, "command": command,
              "static_opt_in": arm_env[STATIC_FLAG], "passed": False}
    summary["arms"].append(record)
    log_path = arm_dir / "server.log"
    server = None
    with log_path.open("w", encoding="utf-8") as log:
        try:
            start = time.monotonic_ns()
            record["launch_monotonic_ns"] = start
            server = subprocess.Popen(command, cwd=args.server_cwd, stdout=log,
                                      stderr=subprocess.STDOUT, env=arm_env,
                                      start_new_session=True)
            wait_ready(f"http://127.0.0.1:{args.port}", server,
                       time.monotonic() + args.startup_timeout, ready_path="/health")
            ready = time.monotonic_ns()
            record["ready_monotonic_ns"] = ready
            record["launch_to_ready_seconds"] = (ready - start) / 1e9
            record["request"] = bounded_request_once(
                f"http://127.0.0.1:{args.port}", args.max_new_tokens,
                args.request_timeout)
        finally:
            if server is not None:
                stop_server(server)
                record["server_exit_code"] = server.returncode
            wait_gpus_empty(args.gpus)
            record["own_processes_cleared"] = True
            (args.output / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    label = "EMBER_GRAPH63_STATIC_PREP" if static else "EMBER_GRAPH63_DECODE_CAPTURE"
    observed = markers(log_path, label)
    record["rank_markers"] = observed
    if static:
        for rank, value in observed.items():
            if not (value.get("graph63_static_prepared") is True
                    and value.get("graph63_capture_complete") is False
                    and value.get("decode_cuda_graph_captured") is False
                    and value.get("capture_bs") == list(range(1, 65))
                    and value.get("target_bs") == 1
                    and value.get("max_bs") == 64
                    and value.get("max_num_token") == 64
                    and value.get("phase") == "static-prepared"
                    and value.get("graph63_decode_capture_calls") == 0
                    and value.get("eager_warmup_invoked") is True):
                raise ValueError(f"static startup state failed at rank {rank}")
        if "EMBER_GRAPH63_DECODE_CAPTURE" in log_path.read_text(errors="replace"):
            raise ValueError("static arm also emitted a decode capture marker")
    elif any(value.get("decode_cuda_graph_captured") is not True
             or value.get("capture_bs") != list(range(1, 65))
             or not isinstance(value.get("graph63_decode_capture_calls"), int)
             or value["graph63_decode_capture_calls"] < 1
             for value in observed.values()):
        raise ValueError("baseline failed decode capture call-count gate")
    if traced:
        audit = audit_archive_opens(trace_file, args.archive_root)
        record["archive_audit"] = audit
        if (not audit["coverage_minimum_met"] or audit["unresolved_count"]
                or audit["failed_archive_attempt_count"]
                or audit["failed_relative_archive_like_count"]):
            record["archive_access_status"] = "inconclusive"
            raise TraceInconclusive("trace coverage or archive path resolution is incomplete")
        if audit["archive_open_hit_count"] or audit["global_node_archive_hit_count"]:
            record["archive_access_status"] = "forbidden_open"
            raise ValueError("static arm opened a declared or archive-like graph file")
        record["archive_access_status"] = "no_declared_archive_open_observed"
    record["passed"] = True
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument("--reservation-id")
    leases.add_argument("--claim-id")
    parser.add_argument("--gpus", nargs=4, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--archive-roots-file", type=Path, required=True,
                        help="approved list of 109 full-node archive roots")
    parser.add_argument("--archive-root", type=Path, action="append", default=[],
                        help="additional absolute full-node archive root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-hostname", required=True)
    parser.add_argument("--server-cwd", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31883)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if (sys.platform != "linux" or socket.gethostname() != args.expected_hostname
            or len(set(args.gpus)) != 4 or args.startup_timeout < 60
            or args.request_timeout < 10
            or args.max_new_tokens < 1):
        parser.error("requires the named Linux host, four unique GPUs and positive bounds")
    if not args.model.is_absolute():
        parser.error("model path must be absolute")
    args.model = args.model.resolve()
    args.source_manifest = args.source_manifest.resolve()
    args.archive_roots_file = args.archive_roots_file.resolve()
    args.server_cwd = args.server_cwd.resolve()
    args.output = args.output.resolve()
    if (args.archive_roots_file.parent != args.source_manifest.parent
            or sha256(args.archive_roots_file) != APPROVED_ROOTS_SHA):
        parser.error("archive root inventory is not the approved adjacent file")
    root_names = args.archive_roots_file.read_text(encoding="utf-8").splitlines()
    if (len(root_names) != APPROVED_ROOT_COUNT or len(set(root_names)) != APPROVED_ROOT_COUNT
            or any(not name or not Path(name).is_absolute() for name in root_names)):
        parser.error("archive root inventory is incomplete or malformed")
    args.archive_root = [Path(name) for name in root_names] + args.archive_root
    if not all(root.is_absolute() and root.is_dir() for root in args.archive_root):
        parser.error("archive roots must be existing absolute directories declared before the run")
    args.archive_root = [root.resolve() for root in args.archive_root]
    result_root = Path(__file__).resolve().parent / "results" / "h20-2026-11-30-graph63-static-smoke"
    if args.output.resolve().parent != result_root:
        parser.error(f"output must be a new child of {result_root}")
    if not args.server_cwd.is_dir() or not (args.model / "model.safetensors.index.json").is_file():
        parser.error("server cwd or model index missing")
    if not shutil.which("strace"):
        parser.error("strace is required for the static file-access arm")
    provenance = source_preflight(args.source_manifest, args.server_cwd)
    lease_id = args.reservation_id or args.claim_id
    lease_kind = "reservation" if args.reservation_id else "claim"
    lease = allocation(lease_id, args.gpus, lease_kind)
    # Three launches: baseline timed, static traced, static timed.
    if remaining_seconds(lease) < 3 * (args.startup_timeout + args.request_timeout + 120):
        parser.error("reservation lacks three startup, request and cleanup budgets")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source_manifest, args.output / "approved-source-manifest.json")
    shutil.copyfile(args.source_manifest.parent / "startup-optin.patch",
                    args.output / "startup-optin.patch")
    shutil.copyfile(args.archive_roots_file, args.output / "approved-archive-roots.txt")
    (args.output / "source-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    summary = {
        "status": "running", "host": socket.gethostname(), "python": sys.executable,
        "source_manifest_sha256": provenance["manifest_sha256"],
        "archive_roots_sha256": APPROVED_ROOTS_SHA,
        "script_sha256": sha256(Path(__file__)),
        "reservation_id": lease_id, "allocation_kind": lease_kind,
        "reservation_end": lease["end"], "gpus": args.gpus,
        "model": str(args.model.resolve()), "model_index_sha256": sha256(args.model / "model.safetensors.index.json"),
        "prompt": PROMPT, "max_new_tokens": args.max_new_tokens,
        "archive_roots": [str(p.resolve()) for p in args.archive_root],
        "timing_scope": "untraced same-host monotonic wall clock; single run per mode, exploratory",
        "arms": [],
    }
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(args.gpus), "PYTHONUNBUFFERED": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE": "0", "TORCHDYNAMO_DISABLE": "1",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0", "NVSHMEM_DISABLE_NCCL": "1",
        "NCCL_IB_DISABLE": "1", "NVSHMEM_REMOTE_TRANSPORT": "none",
        "PYTORCH_CUDA_ALLOC_CONF": "pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
    })
    for name in ("EMBER_FOUNDRY_CUSTOM_AR_PROBE", "EMBER_FOUNDRY_TP4_PULL_OBSERVE",
                 "EMBER_FOUNDRY_TP4_PULL_RESTORE", "EMBER_BATCH_DIAGNOSTIC"):
        env.pop(name, None)
    summary["server_env"] = {name: env[name] for name in (
        "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION",
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE", "TORCHDYNAMO_DISABLE",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE", "NVSHMEM_DISABLE_NCCL", "NCCL_IB_DISABLE",
        "NVSHMEM_REMOTE_TRANSPORT", "PYTORCH_CUDA_ALLOC_CONF")}
    base = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.model),
        "--tp-size", "4", "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "bfloat16", "--context-length", "256",
        "--max-running-requests", "64", "--mem-fraction-static", "0.6",
        "--disable-radix-cache", "--attention-backend", "flashinfer",
        "--cuda-graph-backend-decode", "full", "--cuda-graph-backend-prefill", "disabled",
        "--disable-cuda-graph-padding", "--cuda-graph-max-bs-decode", "64",
        "--cuda-graph-bs-decode", *map(str, range(1, 65)),
        "--enforce-disable-flashinfer-allreduce-fusion",
    ]
    try:
        run_arm(args, "baseline-timed", False, base, env, summary,
                lease_id, lease_kind, lease["end"])
        expected = summary["arms"][0]["request"]["output_ids"]
        run_arm(args, "static-traced", True, base, env, summary,
                lease_id, lease_kind, lease["end"])
        summary["output_ids_match"] = summary["arms"][-1]["request"]["output_ids"] == expected
        if not summary["output_ids_match"]:
            raise ValueError("traced static output_ids differ from baseline")
        run_arm(args, "static-timed", False, base, env, summary,
                lease_id, lease_kind, lease["end"])
        summary["output_ids_match"] = summary["arms"][-1]["request"]["output_ids"] == expected
        if not summary["output_ids_match"]:
            raise ValueError("timed static output_ids differ from baseline")
        summary["status"] = "passed-smoke"
    except TraceInconclusive as exc:
        summary["status"] = "inconclusive"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
